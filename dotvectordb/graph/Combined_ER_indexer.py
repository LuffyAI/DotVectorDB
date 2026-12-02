
from .entity_indexer import EntityIndexer
from .relationship_indexer import RelationshipIndexer
from tqdm.asyncio import tqdm_asyncio
from .indexer_helpers import save_input_and_output_tokens_for_llm, log_failure, ExtractedRelationship
from dotvectordb.graph.relationship_indexer import ExtractedRelationship
from dotvectordb.construction_prompts.combined_ER_prompt import (
    ExtractedEntitiesAndRelationships,
    ER_RECOGNITION_PROMPT,
    INPUT_EXAMPLE,
    OUTPUT_EXAMPLE,
    
)
import json
import re
import traceback
import asyncio
import numpy as np
from model2vec import StaticModel
from tqdm.asyncio import tqdm_asyncio

class CombinedEntityRelationshipIndexer(EntityIndexer, RelationshipIndexer):
    def __init__(
        self,
        conn,
        lock,
        language_model,
        embedding_model,
        hash_func,
        entity_groups,
        add_embedding_func,
        max_relation_keywords=None,
        max_relation_keywords_token_size=None,
        max_keyword_token_size=None,
        max_entity_relation_description_token_size=None,
        recommended_entity_relation_description_token_size=None,
        summary_language=None,
        entity_extract_prompt=None,
        entity_input_example=None,
        entity_output_example=None,
        relationship_extract_prompt=None,
        relationship_input_example=None,
        relationship_output_example=None,
        relationship_entity_example=None,
        skip_embeddings=False,
    ):
        self.er_prompt = ER_RECOGNITION_PROMPT
        self.er_input_example = INPUT_EXAMPLE 
        self.er_output_example = OUTPUT_EXAMPLE
        EntityIndexer.__init__(
            self,
            conn=conn,
            lock=lock,
            language_model=language_model,
            embedding_model=embedding_model,
            hash_func=hash_func,
            entity_groups=entity_groups,
            add_embedding_func=add_embedding_func,
            max_entity_relation_description_token_size=max_entity_relation_description_token_size,
            recommended_entity_relation_description_token_size=recommended_entity_relation_description_token_size,
            summary_language=summary_language,
            entity_extract_prompt=entity_extract_prompt,
            entity_input_example=entity_input_example,
            entity_output_example=entity_output_example,
            skip_embeddings=skip_embeddings,
        )
        RelationshipIndexer.__init__(
            self,
            conn=conn,
            lock=lock,
            language_model=language_model,
            hash_func=hash_func,
            embedding_model=embedding_model,
            add_embedding_func=add_embedding_func,
            max_relation_keywords=max_relation_keywords,
            max_relation_keywords_token_size=max_relation_keywords_token_size,
            max_keyword_token_size=max_keyword_token_size,
            max_entity_relation_description_token_size=max_entity_relation_description_token_size,
            recommended_entity_relation_description_token_size=recommended_entity_relation_description_token_size,
            summary_language=summary_language,
            relationship_extract_prompt=relationship_extract_prompt,
            relationship_input_example=relationship_input_example,
            relationship_output_example=relationship_output_example,
            relationship_entity_example=relationship_entity_example,
            skip_embeddings=skip_embeddings,
        )
    ##########################################################################
    #       Concurrent Entity & Relationship Extraction                      #
    ##########################################################################
    async def get_llm_entity_relationship_extraction(self, prompt, chunk_hash):
            try:
                response = await self.language_model(
                    prompt,
                    structuredInput=ExtractedEntitiesAndRelationships,
                )
                print(json.dumps(response[0], indent=2, ensure_ascii=False))
                return response
            except Exception as error:
                await log_failure(
                            conn=self.conn,
                            lock=self.lock,
                            phase="entity_and_relationships",
                            item_type="chunk",
                            item_id=chunk_hash,
                            error=error,
                        )
                traceback.print_exc()
                print(f"Error extracting entities: {error}")
                return 0

    async def validate_llm_entity_relationship_extraction_output(self, response, chunk_hash, number_to_group_map, embedding_model_hash_str, sentence_range):
        """Return prepared entities, relationships, and their initial insertion counts."""
        validated_entities, new_entities_added = await self.validate_llm_entity_extraction_output(
            response, chunk_hash, number_to_group_map, embedding_model_hash_str,
        )
        if validated_entities is None:
            return None, None, 0, 0

        try:
            entity_name_tokens = [
                (entity.entity_id, set(re.findall(r"\w+", entity.entity_name.lower())))
                for entity in validated_entities
            ]
            valid_relationships = []
            for relation in response[0]["relations"]:
                endpoint_ids = []
                for endpoint in (relation["src_entity_name"], relation["dst_entity_name"]):
                    endpoint_tokens = set(re.findall(r"\w+", endpoint.lower()))
                    best_id = None
                    best_score = 0.0
                    for entity_id, tokens in entity_name_tokens:
                        union = endpoint_tokens | tokens
                        score = len(endpoint_tokens & tokens) / len(union) if union else 0.0
                        if score > best_score:
                            best_id, best_score = entity_id, score
                    if best_score < 0.70:
                        break
                    endpoint_ids.append(best_id)
                if len(endpoint_ids) != 2:
                    continue
                src_id, dst_id = endpoint_ids
                supporting_lines = relation.get("supporting_lines")
                if not isinstance(supporting_lines, list):
                    raise ValueError("supporting_lines must be a list of line labels")
                normalized_lines = set()
                for line in supporting_lines:
                    if not isinstance(line, str) or re.fullmatch(r"l[1-9][0-9]*", line.lower()) is None:
                        raise ValueError(f"Invalid supporting line label: {line!r}")
                    line = line.lower()
                    if int(line[1:]) not in sentence_range:
                        raise ValueError(f"Supporting line {line!r} is outside the chunk's sentence range")
                    normalized_lines.add(line)

                description = relation["description"]
                valid_relationships.append(ExtractedRelationship(
                    relation_id=self.hash_func(f"{src_id}_{dst_id}"),
                    src_id=src_id,
                    dst_id=dst_id,
                    description=description,
                    lines=sorted(normalized_lines, key=lambda line: int(line[1:])),
                    tokens=len(self.embedding_model.tokenize(json.dumps(relation, indent=2))),
                    is_summarized=(
                        len(self.embedding_model.tokenize(description))
                        <= self.max_entity_relation_description_token_size
                    ),
                    embedding_model=embedding_model_hash_str,
                    keywords=[],
                ))
            return validated_entities, valid_relationships, new_entities_added, 0
        except Exception as error:
            await log_failure(
                conn=self.conn,
                lock=self.lock,
                phase="relation",
                item_type="chunk",
                item_id=chunk_hash,
                error=error,
            )
            print(f"Error validating combined entity and relationship extraction: {error}")
            return None, None, 0, 0

    async def add_entities_and_relationships_to_the_database(
        self, validated_entities, valid_relationships, chunk_hash, total_tokens,
    ):
        async with self.lock:
            try:
                new_entities_added = 0
                new_relationships_added = 0
                for entity in validated_entities:
                    new_entities_added = await self.add_entity_to_database(
                        entity, chunk_hash, new_entities_added,
                    )
                for relation in valid_relationships:
                    relation.keywords = "None"
                    new_relationships_added = await self.add_relationship_to_database(
                        relation, chunk_hash, new_relationships_added,
                    )
                await self.conn.execute(
                    "UPDATE chunk SET are_entities_extracted = 1, are_relations_extracted = 1 WHERE chunk_id = ?",
                    (chunk_hash,),
                )
                await save_input_and_output_tokens_for_llm(self.conn, total_tokens, "entity_and_relationships")
                await self.conn.commit()
                return new_entities_added + new_relationships_added
            except Exception as error:
                await self.conn.rollback()
                await log_failure(
                    conn=self.conn,
                    lock=self.lock,
                    phase="entity",
                    item_type="chunk",
                    item_id=chunk_hash,
                    error=error,
                    lock_held=True,
                )
                traceback.print_exc()
                print(f"Error saving extracted entities and relationships: {error}")
                return 0
    
    async def extract_entities_and_relationships(self, entity_groups_prompt, number_to_group_map, chunk):
            if not self.conn:
                    raise RuntimeError("Database not opened")
    
            # Prepare the chunk
            try:
                chunk_hash = self.hash_func(chunk)
                embedding_model_hash = self.hash_func(
                    self.embedding_model.model_name
                )
                embedding_model_hash_str = f"{embedding_model_hash}"
                transformed_chunk, sentence_range = await self.get_sentence_highlighted_version_of_chunk(chunk_hash)
                ENTITY_AND_RELATIONSHIP_PROMPT_FILLED = self.er_prompt.format(
                    entity_types=entity_groups_prompt,
                    chunk=transformed_chunk,
                    input_example=self.er_input_example,
                    output_example=self.er_output_example,
                    language=self.summary_language,
                )
            except Exception as error:
                await self.log_failure(
                    "entity_and_relationships",
                    "chunk",
                    locals().get("chunk_hash", "unknown"),
                    error,
                )
                traceback.print_exc()
                raise RuntimeError(
                    f"Error preparing entity recognition prompt: {error}"
                )

            # Call the model
            response = await self.get_llm_entity_relationship_extraction(ENTITY_AND_RELATIONSHIP_PROMPT_FILLED, chunk_hash)
            if response == 0:
                return 0

            # Validate the entities and relationships returned from the LLM
            validated_entities, valid_relationships, new_entities_added, new_relationships_added = await self.validate_llm_entity_relationship_extraction_output(
                response=response,
                chunk_hash=chunk_hash,
                number_to_group_map=number_to_group_map,
                embedding_model_hash_str=embedding_model_hash_str,
                sentence_range=sentence_range,
            )
            if validated_entities is None or valid_relationships is None:
                return 0

            # Add entities & relationships to the database
            return await self.add_entities_and_relationships_to_the_database(
                validated_entities, valid_relationships, chunk_hash, response[1],
            )

    async def extract_entities_and_relationships_from_ingested_chunks(
        self,
        async_cooldown=60,
        requests_per_minute=1000,
        verbose=True,
    ):
        if not self.conn:
            raise RuntimeError("Database connection is not established")
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be greater than 0")
        if async_cooldown <= 0:
            raise ValueError("async_cooldown must be greater than 0")

        max_tries = 4
        current_try = 0

        while current_try < max_tries:
            chunks = await self.get_chunks_waiting_for_entity_extraction()
            if not chunks:
                break
            current_try += 1

            if verbose:
                print(f"Found {len(chunks)} chunks waiting for entity extraction.")

            group_prompt, _, number_to_group_map = (
                self.prepare_entity_group_mapping()
            )
            progress = tqdm_asyncio(
                total=None,
                desc="Extracting Entities",
                bar_format="{desc}: {n} entities [{elapsed}, {rate_fmt}]",
            )

            for batch_start in range(0, len(chunks), requests_per_minute):
                batch = chunks[batch_start:batch_start + requests_per_minute]
                results = await asyncio.gather(
                    *(
                        self.extract_entities_and_relationships(
                            entity_groups_prompt=group_prompt,
                            number_to_group_map=number_to_group_map,
                            chunk=chunk[0],
                        )
                        for chunk in batch
                    ),
                    return_exceptions=True,
                )

                for result in results:
                    if not isinstance(result, Exception):
                        progress.update(result)

                if verbose:
                    batch_number = batch_start // requests_per_minute + 1
                    print(
                        f"Finished batch {batch_number}: "
                        f"{len(batch)} chunks processed"
                    )
                    for index, result in enumerate(results):
                        if isinstance(result, Exception):
                            print(f"Chunk {batch_start + index} failed: {result}")

                if batch_start + requests_per_minute < len(chunks):
                    if verbose:
                        print(f"Cooling down for {async_cooldown} seconds...")
                    await asyncio.sleep(async_cooldown)

        if current_try == max_tries:
            remaining_chunks = await self.get_chunks_waiting_for_entity_extraction()
            if remaining_chunks:
                raise RuntimeError(
                    f"Entity extraction failed after {max_tries} attempts: "
                    f"{len(remaining_chunks)} chunks still require extraction."
                )

        
