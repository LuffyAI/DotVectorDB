/*********************************
---->  SETTINGS <----
Purpose: This file contains the settings for the database.
- journal_mode: WAL (Write-Ahead Logging) is enabled for better concurrency and performance.
- busy_timeout: Set to 10000 milliseconds (10 seconds) to handle database locks gracefully.
- temp_store: Set to MEMORY to store temporary tables in memory for faster access.
- mmap_size: Set to 30GB to allow memory-mapped I/O for large databases
- cache_size: Set to -200000 pages (negative value indicates size in KB) to control the number of pages in the cache.
- foreign_keys: Enabled to enforce foreign key constraints for data integrity.
*********************************/
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 10000;
PRAGMA temp_store = MEMORY;
PRAGMA mmap_size = 30000000000;
PRAGMA cache_size = -200000;
PRAGMA foreign_keys = ON;
/*********************************
----> global_config <----
Purpose: This file contains the schema for the global_config metadata in the database.
- id: This ensures the SQL table strictly holds a single row and column.
- current_version_count: After every write operation to the database, this integer is incremented by 1.
- bitmap_in_progress: This boolean flag indicates whether the bitmap construction is currently in progress.
- entity_bm25_in_progress: This boolean flag indicates whether the entity BM25 construction is currently in progress.
- relationship_bm25_in_progress: This boolean flag indicates whether the relationship BM25 construction is currently in progress.
- bitmap_phase_checkpoints: This JSON object stores the checkpoints for each phase of the bitmap construction process.
- bitmap_pending_inputs: This JSON object stores the pending inputs for the bitmap construction process.
- new_entities: This JSON array stores the newly added entities that have not yet been processed for embedding or BM25 construction.
- updated_entities: This JSON array stores the updated entities that have not yet been processed for embedding or BM25 construction.
- description_version: This integer represents the version of the description generated for the database. It is incremented whenever a new description is generated.
- description: This JSON object stores the generated description of the database, which includes information about the entities, relationships, and other relevant metadata.
- DIM: This integer represents the dimensionality of the embeddings used in the database. It is set when the embedding model is initialized.
- embedding_model_id: This integer is a foreign key that references the id of the embedding model used for generating embeddings in the database. It is set when the embedding model is initialized.
- num_chunks: This integer represents the total number of chunks in the database. It is updated automatically by triggers when chunks are added or removed.
- num_entities: This integer represents the total number of entities in the database.
- num_relations: This integer represents the total number of relationships in the database.
- total_chunk_tokens: This integer represents the total number of tokens in all chunks in the database. It is updated automatically by triggers when chunks are added or removed.
- total_entity_tokens: This integer represents the total number of tokens in all entities in the database. It is updated automatically by triggers when entities are added or removed.
- total_relationship_tokens: This integer represents the total number of tokens in all relationships in the database. It is updated automatically by triggers when relationships are added or removed.  
- average_chunk_tokens: This real number represents the average number of tokens per chunk in the database. It is calculated as total_chunk_tokens / num_chunks.
- avg_entity_tokens: This real number represents the average number of tokens per entity in the database. It is calculated as total_entity_tokens / num_entities.
- avg_relationship_tokens: This real number represents the average number of tokens per relationship in the database. It is calculated as total_relationship_tokens / num_relations.
- avg_degree: This real number represents the average degree of entities in the database. It is calculated as the total number of relationships divided by the total number of entities.
- max_degree: This integer represents the maximum degree of any entity in the database. It is updated automatically by triggers when relationships are added or removed.
- min_degree: This integer represents the minimum degree of any entity in the database. It is updated automatically by triggers when relationships are added or removed.
*********************************/
CREATE TABLE IF NOT EXISTS global_config (
    id INT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    current_version_count INTEGER NOT NULL,
    bitmap_in_progress BOOLEAN NOT NULL DEFAULT FALSE,
    entity_bm25_in_progress BOOLEAN NOT NULL DEFAULT FALSE,
    relationship_bm25_in_progress BOOLEAN NOT NULL DEFAULT FALSE,
    bitmap_phase_checkpoints JSON NOT NULL DEFAULT '{}',
    bitmap_pending_inputs JSON NOT NULL DEFAULT '{}',
    new_entities JSON NOT NULL DEFAULT '[]',
    updated_entities JSON NOT NULL DEFAULT '[]',
    description_version INTEGER NOT NULL,
    description JSON,
    DIM INTEGER,
    embedding_model_id INTEGER,
    num_chunks INTEGER,
    num_entities INTEGER,
    num_relations INTEGER,
    total_chunk_tokens INTEGER NOT NULL DEFAULT 0,
    total_entity_tokens INTEGER NOT NULL DEFAULT 0,
    total_relationship_tokens INTEGER NOT NULL DEFAULT 0,
    average_chunk_tokens REAL NOT NULL DEFAULT 0.0,
    avg_entity_tokens REAL NOT NULL DEFAULT 0.0,
    avg_relationship_tokens REAL NOT NULL DEFAULT 0.0,
    avg_degree REAL NOT NULL DEFAULT 0.0,
    max_degree INTEGER NOT NULL DEFAULT 0,
    min_degree INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (embedding_model_id) REFERENCES embedding_model(id) ON DELETE SET NULL
);
/*********************************
----> llm_token_usage <----
Purpose: This file contains the schema for the llm_token_usage metadata in the database.
- id: This is the primary key for the table and is auto-incremented.
- database_version: This is the version of the database when the LLM token usage was recorded. It is used to track the token usage over time and is set to the current_version_count from the global_config table.
- stage: This is a text field that indicates the stage of the construction pipeline, such as "entity", "relation", "global_desc" or "retrieval".
- total_tokens: This is an integer that records the total number of tokens used by the LLM during the specified stage. It is used to monitor and manage the token usage for cost and performance optimization.
*********************************/
CREATE TABLE IF NOT EXISTS llm_token_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    database_version INTEGER,
    stage TEXT NOT NULL,
    total_tokens INTEGER NOT NULL
);

CREATE TRIGGER IF NOT EXISTS set_llm_token_usage_version
AFTER INSERT ON llm_token_usage
FOR EACH ROW
BEGIN
    UPDATE llm_token_usage
    SET database_version = (
        SELECT current_version_count
        FROM global_config
        WHERE id = 1
    )
    WHERE id = NEW.id;
END;
