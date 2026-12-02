import traceback

class ExtractedEntity:
    def __init__(self, entity_id, entity_name, entity_groups, description, tokens, is_summarized, embedding_model):
        self.entity_id = entity_id
        self.entity_name = entity_name
        self.tokens = tokens
        self.entity_groups = entity_groups
        self.entity_description = description
        self.embedding_model = embedding_model
        self.is_summarized = is_summarized
class ExtractedRelationship:
    def __init__(self, relation_id, src_id, dst_id, description, lines, tokens, is_summarized, embedding_model, keywords="None"):
        self.relation_id = relation_id
        self.src_id = src_id
        self.dst_id = dst_id
        self.tokens = tokens
        self.desc = description
        self.lines = lines
        self.keywords = keywords
        self.embedding_model = embedding_model
        self.is_summarized = is_summarized
#############################################################
#   Token Economics Tracking                                #
#############################################################
async def save_input_and_output_tokens_for_llm(conn, total_tokens, phase="entity"):
    await conn.execute(
        """
        INSERT INTO llm_token_usage (stage, total_tokens)
        VALUES (?, ?)
        """,
        (phase, total_tokens),
    )
async def log_failure(
        conn,
        phase,
        lock,
        item_type,
        item_id,
        error,
        lock_held=False,
    ):
        """Persist a processing failure without masking the original error."""
        async def insert_failure():
            await conn.execute(
                """
                INSERT INTO failure_log (
                    phase, item_type, item_id, error_message
                ) VALUES (?, ?, ?, ?)
                """,
                (phase, item_type, str(item_id), str(error)),
            )
            await conn.commit()

        try:
            if lock_held:
                await insert_failure()
            else:
                async with lock:
                    await insert_failure()
        except Exception as logging_error:
            traceback.print_exc()
            print(f"Unable to save failure log: {logging_error}")
