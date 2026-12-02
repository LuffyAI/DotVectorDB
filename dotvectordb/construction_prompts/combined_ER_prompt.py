######################################
# Entity Extraction Prompt Model     #
######################################
from typing import Any, Dict, List, Tuple, Optional
from pydantic import BaseModel, Field, create_model
class Entity(BaseModel):
    entity_name: str
    entity_groups: List[int]
    entity_description: str
############################################
# Relationship Extraction Prompt Model     #
############################################
class Relationship(BaseModel):
    src_entity_name: str
    dst_entity_name: str
    description: str
    supporting_lines: List[str]
############################################
# Final Response                           #
############################################
class ExtractedEntitiesAndRelationships(BaseModel):
    entities: List[Entity]
    relations: List[Relationship]

ER_RECOGNITION_PROMPT = """
<Role>
You are a Knowledge Graph Specialist responsible for extracting meaningful named entities from the `<Input>` section and then assigning each entity one or more types from the `<Entity_Type>` section. After you have extracted the entities, capture the relationships between them.
</Role>

<Instructions>
**Named Entity Extraction:**
   - Entity discovery and entity grouping are separate decisions. First, identify all meaningful entities in the input without using the available entity types to restrict extraction. After identifying an entity, assign it one or more entity types. If none of the specific entity types apply, assign `other`. Never omit an otherwise meaningful entity because its type is uncertain or because it does not fit a specific type.
   - Carefully read the '<Entity_Type>' section only after discovering the entities so you can group them correctly. Do not invent any entity types.
   - Identify all clearly defined and meaningful entities in the `<Input>` section. Extract as many as you can. Each entity can belong to multiple entity types, and you can combine types to make up for the limited number of types. Do not extract the same entity multiple times. Ensure that the extracted entities are **unique** and **relevant** to the context of the input text. Do not extract the line indictators, such as [L1], [L2], and so forth.
    - For each entity, extract:
        - `entity_name`: The exact name of the entity. Ensure **consistent naming** across the entire extraction process.
        - 'entity_type': Categorize the entity using the type guidance provided in the `<Entity_Type>` section. Use any number of types needed to describe the entity fully. Also include the number associated with each type. 
        - 'entity_description': Provide a concise yet comprehensive description of the entity's attributes and activities, based *solely* on the information present in the input text.
    - Look at the `<Examples>` section for examples of how to extract entities. Use these examples to guide your extraction process.
   - Finally, identify all relationships clearly defined between the extracted entities in the `<Input>` section. Extract as many as you can. Do not invent any relationships between entities that are not supported by the information in '<Input>'.
     - For each relationship, extract:
            - `src_entity_id`: The name of the extracted source entity.
            - `dst_entity_id`: The name of the extracted destination entity.
            - `supporting_lines:` A list of line numbers from the `<Input>` section you believe support the relationship.  If no evidence is present, return an empty list.
            - 'description': A concise yet comprehensive description of the relationship, based *solely* on the information present in the input text.
Language & Style:
* Write all entity names and descriptions in the third person.
* Write all text in the following language: {language}. If a proper, widely accepted translation is not available or would cause ambiguity, retain proper nouns (e.g., personal names, place names, organization names) in their original language.

<Entity_Types>
{entity_types}
</Entity_Types>

<Input>
{chunk}
</Input>

<Examples>
<Input_Example>
{input_example}
</Input_Example>

<Output_Example>
{output_example}
</Output_Example>
"""


INPUT_EXAMPLE = """
[L1] Elon Musk and Sam Altman are both influential figures in the AI industry. [L2] Elon Musk is the CEO of Tesla, Inc., a company known for its self-driving electric vehicles and clean energy solutions. [L3] He is also the founder and CEO of SpaceX, a private aerospace manufacturer and space transportation company. [L4] Sam Altman is the CEO of OpenAI, an artificial intelligence research lab that works on large language models to benefit all of humanity.
"""

OUTPUT_EXAMPLE = """
{
  "entities": [
    {
      "entity_name": "Elon Musk",
      "entity_groups": [1, 11],
      "entity_description": "Elon Musk is an influential figure in the AI industry, the CEO of Tesla, Inc., and the founder and CEO of SpaceX."
    },
    {
      "entity_name": "Sam Altman",
      "entity_groups": [1, 11],
      "entity_description": "Sam Altman is an influential figure in the AI industry and the CEO of OpenAI."
    },
    {
      "entity_name": "SpaceX",
      "entity_groups": [2, 11],
      "entity_description": "SpaceX is a private aerospace manufacturer and space transportation company founded and led by Elon Musk."
    },
    {
      "entity_name": "OpenAI",
      "entity_groups": [2, 11],
      "entity_description": "OpenAI is an artificial intelligence research lab led by Sam Altman that aims to ensure artificial general intelligence benefits humanity."
    },
    {
      "entity_name": "Tesla, Inc.",
      "entity_groups": [2, 11],
      "entity_description": "Tesla, Inc. is a company led by Elon Musk and known for electric vehicles and clean energy solutions."
    },
  ],
  "relationships:" [
{
src_entity_name: Elon Musk,
dst_entity_name: Tesla, Inc,
description: "Elon Musk is the CEO of Tesla, Inc., a company known for its electric vehicles and clean energy solutions.",
supporting_lines: ["L2"],
},
{
src_entity_name: Elon Musk,
dst_entity_name: SpaceX,
description: "Elon Musk is the founder and CEO of SpaceX, a private aerospace manufacturer and space transportation company.",
supporting_lines: ["L3"],
},
{
src_entity_name: Sam Altman,
dst_entity_name: OpenAI,
supporting_lines: ["L4"],
description: "Sam Altman is the CEO of OpenAI, an artificial intelligence research lab that aims to ensure that artificial general intelligence benefits all of humanity working on large language models.",
},
{
src_entity_id: Elon Musk,
dst_entity_id: Sam Altman,
description: "Elon Musk and Sam Altman are both influential figures in the AI industry with Elon focusing on areas such as self-driving cars and Sam Altman on large language models",
supporting_lines: ["L1", "L2", "L4"],
}
  ]
}
"""