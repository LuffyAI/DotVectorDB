/*********************************
----> Conversation Memory Tables <----
Purpose: Store conversations, interactions, actions, descriptions, and per-conversation action counts.
*********************************/

/*********************************
----> conversation <----
Purpose: Track the total interactions and current interaction round for each conversation.
*********************************/

CREATE TABLE IF NOT EXISTS conversation (
    conversation_id INTEGER NOT NULL PRIMARY KEY,
    global_interaction_count INTEGER NOT NULL DEFAULT 0,
    interaction_depth INTEGER NOT NULL DEFAULT 1
);

/*********************************
----> action_type <----
Purpose: Define the available action types and their descriptions.
*********************************/

CREATE TABLE IF NOT EXISTS action_type (
    action_type TEXT PRIMARY KEY,
    type_description TEXT
);

/*********************************
----> interaction <----
Purpose: Store each interaction with its conversation, type, sequence number, and round.
*********************************/

CREATE TABLE IF NOT EXISTS interaction (
    interaction_id INTEGER NOT NULL PRIMARY KEY,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    conversation_id INTEGER,
    interaction_number INTEGER,
    interaction_depth INTEGER,
    action_type TEXT,
    content TEXT,
    tokens INTEGER NOT NULL,
    is_described BOOLEAN DEFAULT FALSE,
    FOREIGN KEY (conversation_id) REFERENCES conversation(conversation_id) ON DELETE CASCADE,
    FOREIGN KEY (action_type) REFERENCES action_type(action_type)
);

/*********************************
----> offloaded_tasks <----
Purpose: Store tasks spawned by an interaction and their associated JSON information.
*********************************/

CREATE TABLE IF NOT EXISTS offloaded_tasks (
    interaction_id INTEGER NOT NULL,
    task TEXT NOT NULL,
    info_json JSON,
    PRIMARY KEY (interaction_id, task),
    FOREIGN KEY (interaction_id) REFERENCES interaction(interaction_id) ON DELETE CASCADE
);

/*********************************
----> interaction_description <----
Purpose: Store generated interaction descriptions and their embedding status.
*********************************/

CREATE TABLE IF NOT EXISTS interaction_description (
    interaction_id INTEGER NOT NULL PRIMARY KEY,
    conversation_id INTEGER,
    description TEXT,
    tokens INTEGER NOT NULL,
    is_embedded BOOLEAN DEFAULT FALSE,
    FOREIGN KEY (interaction_id) REFERENCES interaction(interaction_id) ON DELETE CASCADE,
    FOREIGN KEY (conversation_id) REFERENCES conversation(conversation_id) ON DELETE CASCADE
);

/*********************************
----> action <----
Purpose: Store actions connecting source and destination interactions, identified by action_id.
*********************************/

CREATE TABLE IF NOT EXISTS action (
    action_id INTEGER NOT NULL PRIMARY KEY,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    src_interaction INTEGER NOT NULL,
    dst_interaction INTEGER NOT NULL,
    action_type TEXT,
    FOREIGN KEY (src_interaction) REFERENCES interaction(interaction_id) ON DELETE CASCADE,
    FOREIGN KEY (dst_interaction) REFERENCES interaction(interaction_id) ON DELETE CASCADE,
    FOREIGN KEY (action_type) REFERENCES action_type(action_type)
);

/*********************************
----> conversation_action_type_count <----
Purpose: Count uses of each action type within a conversation.
*********************************/

CREATE TABLE IF NOT EXISTS conversation_action_type_count (
    conversation_id INTEGER NOT NULL,
    action_type TEXT NOT NULL,
    interaction_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (conversation_id, action_type),
    FOREIGN KEY (conversation_id) REFERENCES conversation(conversation_id) ON DELETE CASCADE,
    FOREIGN KEY (action_type) REFERENCES action_type(action_type)
);



/*********************************
----> Triggers <----
Purpose: Maintain interaction numbering, round depth, and conversation counts.
*********************************/

/*********************************
----> number_new_interaction <----
Purpose: Assign the next interaction number and current round, update counts, and advance the round after an assistant response.
*********************************/

CREATE TRIGGER IF NOT EXISTS number_new_interaction
AFTER INSERT ON interaction
BEGIN
    UPDATE conversation
    SET global_interaction_count = global_interaction_count + 1
    WHERE conversation_id = NEW.conversation_id;

    UPDATE interaction
    SET interaction_number = (
        SELECT global_interaction_count
        FROM conversation
        WHERE conversation_id = NEW.conversation_id
    ),
    interaction_depth = (
        SELECT interaction_depth
        FROM conversation
        WHERE conversation_id = NEW.conversation_id
    )
    WHERE interaction_id = NEW.interaction_id;

    INSERT INTO conversation_action_type_count (conversation_id, action_type, interaction_count)
    VALUES (NEW.conversation_id, NEW.action_type, 1)
    ON CONFLICT (conversation_id, action_type) DO UPDATE SET
        interaction_count = interaction_count + 1;

    UPDATE conversation
    SET interaction_depth = interaction_depth + 1
    WHERE conversation_id = NEW.conversation_id
      AND NEW.action_type = 'assistant_response';
END;

/*********************************
----> remove_interaction_counts <----
Purpose: Decrease conversation counts and renumber later interactions; removing an assistant response also decreases later round depths.
*********************************/

CREATE TRIGGER IF NOT EXISTS remove_interaction_counts
AFTER DELETE ON interaction
BEGIN
    UPDATE conversation
    SET global_interaction_count = global_interaction_count - 1,
        interaction_depth = interaction_depth - CASE WHEN OLD.action_type = 'assistant_response' THEN 1 ELSE 0 END
    WHERE conversation_id = OLD.conversation_id;

    UPDATE conversation_action_type_count
    SET interaction_count = interaction_count - 1
    WHERE conversation_id = OLD.conversation_id AND action_type = OLD.action_type;

    UPDATE interaction
    SET interaction_number = interaction_number - 1,
        interaction_depth = interaction_depth - CASE WHEN OLD.action_type = 'assistant_response' THEN 1 ELSE 0 END
    WHERE conversation_id = OLD.conversation_id
      AND interaction_number > OLD.interaction_number;
END;
