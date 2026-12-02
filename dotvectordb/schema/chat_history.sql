/*********************************
----> chat_history <----
Purpose: Keep the legacy chat history table for the older implementation.
*********************************/

CREATE TABLE IF NOT EXISTS chat_history (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    rag_function TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

/*********************************
----> Indexes <----
Purpose: Index legacy chat history by creation time and message ID.
*********************************/

CREATE INDEX IF NOT EXISTS chat_history_created_at_index
ON chat_history (created_at, message_id);