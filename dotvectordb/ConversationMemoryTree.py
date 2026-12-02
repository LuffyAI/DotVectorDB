from .UnstructuredGraphConstructor import UnstructuredGraphConstructor
from .construction_prompts.ConversationMemoryPrompts import (
    DEFAULT_CHATGPT_ACTION_TYPES,
    HUMAN_INPUT_PROMPT,
    ASSISTANT_RESPONSE_PROMPT,
    INTERMEDIATE_STEP_PROMPT,
    HumanInput,
    AssistantResponse,
    IntermediateAnalysis,
)
import traceback
import json
from tqdm.asyncio import tqdm_asyncio


class ConversationMemoryTree(UnstructuredGraphConstructor):
    ############################################################
    #   Initialization Functions                             #
    ############################################################
    def __init__(self, *args, action_types=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_types = action_types
    async def _initialize_default_schema(self) -> None:
            """Initialize the default schema for the database, including tables for chunks, entities, relationships, failure logs, chat history, and query embeddings."""
            try:
                self._require_open_connection()
                chunks_sql = self._read_schema_file("chunk.sql")
                conversation_sql = self._read_schema_file("conversation.sql")
                async with self.lock:
                    await self.conn.executescript(chunks_sql)
                    await self.conn.executescript(conversation_sql)
                    await self.conn.commit()
                await self.add_action_types(self.action_types)
                if self.verbose:
                    print("Default schema initialized successfully.")
            except Exception as e:
                traceback.print_exc()
                raise RuntimeError(f"Error in the initialize_default_schema function inside DotVectorDB: {e}")
    ############################################################
    #   Validation Functions                                 #
    ############################################################
    def validate_llm_task_numbers(self, response, node_type, task_number_mapping):
        """Require one response entry for every expected task number."""
        entries = response["TaskClarity"] if node_type == "assistant_response" else response["offloaded_task_progress"]
        returned_numbers = [entry["task_num"] for entry in entries]
        expected_numbers = set(task_number_mapping)
        if (
            any(type(number) is not int for number in returned_numbers)
            or len(returned_numbers) != len(expected_numbers)
            or set(returned_numbers) != expected_numbers
        ):
            raise ValueError(
                f"LLM response must include every task exactly once. "
                f"Expected {sorted(expected_numbers)}, received {returned_numbers}."
            )

    async def isActionTypesFormatCorrect(self, action_types):
        """Check for a dictionary of action-type names and descriptions."""
        return isinstance(action_types, dict) and all(
            isinstance(name, str) and isinstance(description, str)
            for name, description in action_types.items()
        )
    ############################################################
    #   Add Functions                                        #
    ############################################################
    async def add_conversation(self, conversation_id) -> None:
        """Insert a conversation with the schema's default counts and depth."""
        self._require_open_connection()
        async with self.lock:
            try:
                await self.conn.execute(
                    "INSERT INTO conversation (conversation_id) VALUES (?)",
                    (conversation_id,),
                )
                await self.conn.commit()
            except Exception as e:
                await self.conn.rollback()
                traceback.print_exc()
                raise RuntimeError(f"Error in add_conversation: {e}") from e
    async def add_action_types(self, action_types=None) -> None:
        """Add supplied action types, defaulting to the ChatGPT action types."""
        self._require_open_connection()
        existing_action_types = await self.get_action_types()
        if action_types is None:
            action_types = DEFAULT_CHATGPT_ACTION_TYPES
        if not await self.isActionTypesFormatCorrect(action_types):
            raise ValueError("action_types must be a dictionary of string names and string descriptions.")
        if not action_types and not existing_action_types:
            raise ValueError("No action types exist. Please provide at least one action type and its description.")
        missing_types = {"human_input", "assistant_response"} - (existing_action_types.keys() | action_types.keys())
        if missing_types:
            raise ValueError(f"Required action types are missing: {', '.join(sorted(missing_types))}")
        async with self.lock:
            try:
                for name, description in action_types.items():
                    await self.conn.execute(
                        "INSERT OR IGNORE INTO action_type(action_type, type_description) VALUES (?, ?)",
                        (name, description),
                    )
                await self.conn.commit()
            except Exception:
                await self.conn.rollback()
                raise

    async def add_interaction(self, interaction_id, conversation_id, action_type, content) -> None:
        """Insert an interaction with the schema's default processing flags."""
        self._require_open_connection()
        tokens = len(self.tokenizer.encode(content))
        async with self.lock:
            try:
                await self.conn.execute(
                    """
                    INSERT INTO interaction (interaction_id, conversation_id, action_type, content, tokens)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (interaction_id, conversation_id, action_type, content, tokens),
                )
                await self.conn.commit()
            except Exception as e:
                await self.conn.rollback()
                traceback.print_exc()
                raise RuntimeError(f"Error in add_interaction: {e}") from e

    async def add_llm_interaction_description(self, interaction_id, conversation_id, description) -> None:
        """Save an interaction description and its token count, marking the interaction as described."""
        self._require_open_connection()
        tokens = len(self.tokenizer.encode(description))
        async with self.lock:
            try:
                await self.conn.execute(
                    """
                    INSERT INTO interaction_description (interaction_id, conversation_id, description, tokens)
                    VALUES (?, ?, ?, ?)
                    """,
                    (interaction_id, conversation_id, description, tokens),
                )
                await self.conn.execute(
                    "UPDATE interaction SET is_described = TRUE WHERE conversation_id = ? AND interaction_id = ?",
                    (conversation_id, interaction_id),
                )
                await self.conn.commit()
            except Exception as e:
                await self.conn.rollback()
                traceback.print_exc()
                raise RuntimeError(f"Error in add_llm_interaction_description: {e}") from e

    async def set_offloaded_task(self, interaction_id, task, info_json) -> None:
        """Save the JSON information for a task spawned by the interaction."""
        self._require_open_connection()
        async with self.lock:
            try:
                await self.conn.execute(
                    """
                    INSERT INTO offloaded_tasks (interaction_id, task, info_json)
                    VALUES (?, ?, ?)
                    ON CONFLICT (interaction_id, task) DO UPDATE SET
                        info_json = excluded.info_json
                    """,
                    (interaction_id, task, json.dumps(info_json)),
                )
                await self.conn.commit()
            except Exception as e:
                await self.conn.rollback()
                traceback.print_exc()
                raise RuntimeError(f"Error in set_offloaded_task: {e}") from e



    async def update_offloaded_tasks_from_llm(self, input, node_type, response):
        """Save extracted tasks, intermediate progress, and final visibility assessments."""
        human_input = input if node_type == "human_input" else next(
            node for node in input if node["action_type"] == "human_input"
        )
        interaction_id = human_input["interaction_id"]
        tasks = await self.get_all_offloaded_tasks(interaction_id)
        task_number_mapping = self.prepare_task_number_mapping(tasks)
        if node_type != "human_input":
            self.validate_llm_task_numbers(response, node_type, task_number_mapping)
        tasks_by_name = {task["task"]: task["info_json"] for task in tasks}
        next_task_num = max((info["task_num"] for info in tasks_by_name.values()), default=0) + 1
        changed_tasks = set()
        if node_type == "human_input":
            new_tasks = response["current_offloaded_tasks"]
            if not new_tasks:
                raise ValueError("Human-input extraction must return at least one offloaded task.")
        elif node_type == "assistant_response":
            for assessment in response["TaskClarity"]:
                name = task_number_mapping[assessment["task_num"]]["task"]
                tasks_by_name[name]["final_response"] = assessment
                changed_tasks.add(name)
            new_tasks = []
        else:
            current_action = next(
                node for node in reversed(input)
                if node["action_type"] not in {"human_input", "assistant_response"}
            )
            for progress in response["offloaded_task_progress"]:
                name = task_number_mapping[progress["task_num"]]["task"]
                if progress["worked_on"]:
                    steps = tasks_by_name[name]["steps"]
                    steps[:] = [step for step in steps if step["interaction_id"] != current_action["interaction_id"]]
                    steps.append({
                        "interaction_id": current_action["interaction_id"],
                        "task_update": progress["task_update"],
                        "current_action_summary": response["current_action_summary"],
                    })
                    changed_tasks.add(name)
            new_tasks = response["new_tasks"]
        for name in new_tasks:
            if name not in tasks_by_name:
                tasks_by_name[name] = {"task_num": next_task_num, "steps": []}
                next_task_num += 1
                if node_type not in {"human_input", "assistant_response"}:
                    tasks_by_name[name]["steps"].append({
                        "interaction_id": current_action["interaction_id"],
                        "task_update": response["current_action_summary"],
                        "current_action_summary": response["current_action_summary"],
                    })
                changed_tasks.add(name)
        for name in changed_tasks:
            await self.set_offloaded_task(interaction_id, name, tasks_by_name[name])

    async def add_action(self, action_id, src_interaction, dst_interaction, action_type) -> None:
        """Insert a typed action connecting two interactions."""
        self._require_open_connection()
        async with self.lock:
            try:
                await self.conn.execute(
                    """
                    INSERT INTO action (action_id, src_interaction, dst_interaction, action_type)
                    VALUES (?, ?, ?, ?)
                    """,
                    (action_id, src_interaction, dst_interaction, action_type),
                )
                await self.conn.commit()
            except Exception as e:
                await self.conn.rollback()
                traceback.print_exc()
                raise RuntimeError(f"Error in add_action: {e}") from e
    ############################################################
    #   Get Functions                                          #
    ############################################################
    async def get_all_offloaded_tasks(self, interaction_id):
        """Return tasks spawned by the interaction, with decoded JSON information."""
        self._require_open_connection()
        async with self.conn.execute(
            "SELECT * FROM offloaded_tasks WHERE interaction_id = ?",
            (interaction_id,),
        ) as cursor:
            rows = await cursor.fetchall()
            columns = [column[0] for column in cursor.description]
        tasks = [dict(zip(columns, row)) for row in rows]
        for task in tasks:
            task["info_json"] = json.loads(task["info_json"]) if task["info_json"] is not None else None
        return tasks

    async def get_conversation(self, conversation_id):
        """Return the conversation dictionary, or None if it does not exist."""
        self._require_open_connection()
        async with self.conn.execute(
            "SELECT * FROM conversation WHERE conversation_id = ?",
            (conversation_id,),
        ) as cursor:
            row = await cursor.fetchone()
            return self._transform_SQL_row_to_dict(row, cursor)

    async def get_all_interactions(self, conversation_id):
        """Return the conversation's interactions as dictionaries."""
        self._require_open_connection()
        async with self.conn.execute(
            "SELECT * FROM interaction WHERE conversation_id = ? ORDER BY interaction_number",
            (conversation_id,),
        ) as cursor:
            rows = await cursor.fetchall()
            columns = [column[0] for column in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    async def get_recent_interaction_history(self, interaction_id, token_limit=5000):
        """Return earlier messages within the token budget, in chronological order."""
        self._require_open_connection()
        self._require_size_positive(token_limit, "token_limit")
        async with self.conn.execute(
            "SELECT conversation_id, interaction_number, action_type FROM interaction WHERE interaction_id = ?",
            (interaction_id,),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            raise ValueError("Interaction does not exist.")
        conversation_id, interaction_number, action_type = row
        if action_type not in {"human_input", "assistant_response"}:
            raise ValueError("Interaction must be a human_input or assistant_response node.")
        history = []
        total_tokens = 0
        async with self.conn.execute(
            """
            SELECT * FROM interaction
            WHERE conversation_id = ? AND interaction_number < ?
              AND (
                  action_type IN ('human_input', 'assistant_response')
                  OR EXISTS (
                      SELECT 1 FROM interaction_description
                      WHERE interaction_description.interaction_id = interaction.interaction_id
                  )
              )
            ORDER BY interaction_number DESC
            """,
            (conversation_id, interaction_number),
        ) as cursor:
            columns = [column[0] for column in cursor.description]
            while (row := await cursor.fetchone()) is not None:
                interaction = dict(zip(columns, row))
                if interaction["action_type"] in {"human_input", "assistant_response"}:
                    tokens = interaction["tokens"]
                else:
                    summary = await self.get_intermediate_action_summary(interaction["interaction_id"])
                    tokens = len(self.tokenizer.encode(summary))
                if total_tokens + tokens > token_limit:
                    break
                history.append(interaction)
                total_tokens += tokens
        history.reverse()
        return history

    async def get_incident_edges_of_important_node(self, interaction_id):
        """Return incident actions for a human input or assistant response."""
        self._require_open_connection()
        async with self.conn.execute(
            "SELECT action_type FROM interaction WHERE interaction_id = ?",
            (interaction_id,),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            raise ValueError("Interaction does not exist.")
        if row[0] not in {"human_input", "assistant_response"}:
            raise ValueError("Interaction must be a human_input or assistant_response node.")
        async with self.conn.execute(
            "SELECT * FROM action WHERE src_interaction = ? OR dst_interaction = ?",
            (interaction_id, interaction_id),
        ) as cursor:
            rows = await cursor.fetchall()
            columns = [column[0] for column in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    async def get_action_by_id(self, action_id):
        """Return the action dictionary, or None if it does not exist."""
        self._require_open_connection()
        async with self.conn.execute(
            "SELECT * FROM action WHERE action_id = ?",
            (action_id,),
        ) as cursor:
            row = await cursor.fetchone()
            return self._transform_SQL_row_to_dict(row, cursor)

    async def get_all_actions(self, conversation_id):
        """Return the conversation's actions as dictionaries."""
        self._require_open_connection()
        async with self.conn.execute(
            """
            SELECT action.* FROM action
            JOIN interaction ON interaction.interaction_id = action.src_interaction
            WHERE interaction.conversation_id = ?
            """,
            (conversation_id,),
        ) as cursor:
            rows = await cursor.fetchall()
            columns = [column[0] for column in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    async def get_interaction_description(self, interaction_id):
        """Return the interaction description dictionary, or None if it does not exist."""
        self._require_open_connection()
        async with self.conn.execute(
            "SELECT * FROM interaction_description WHERE interaction_id = ?",
            (interaction_id,),
        ) as cursor:
            row = await cursor.fetchone()
            return self._transform_SQL_row_to_dict(row, cursor)

    async def get_intermediate_action_summary(self, interaction_id):
        """Return the current_action_summary from an interaction's saved LLM description."""
        description = await self.get_interaction_description(interaction_id)
        if description is None:
            raise ValueError(f"Interaction {interaction_id} has no saved LLM description.")
        return json.loads(description["description"])["current_action_summary"]

    async def get_action_types(self) -> dict[str, str]:
        """Return stored action-type names and their descriptions."""
        self._require_open_connection()
        try:
            async with self.conn.execute("SELECT action_type, type_description FROM action_type") as cursor:
                rows = await cursor.fetchall()
            return dict(rows)
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(f"Error in get_action_types: {e}") from e

    async def get_all_interactions_waiting_llm_description(self):
        """Return interactions that have not been described."""
        self._require_open_connection()
        async with self.conn.execute(
            "SELECT * FROM interaction WHERE is_described = FALSE"
        ) as cursor:
            rows = await cursor.fetchall()
            columns = [column[0] for column in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    async def get_all_interactions_waiting_embedding(self):
        """Return interaction descriptions that have not been embedded."""
        self._require_open_connection()
        async with self.conn.execute(
            "SELECT * FROM interaction_description WHERE is_embedded = FALSE"
        ) as cursor:
            rows = await cursor.fetchall()
            columns = [column[0] for column in cursor.description]
        return [dict(zip(columns, row)) for row in rows]

    ############################################################
    #   Description and Embedding Functions                    #
    ############################################################
    def prepare_task_number_mapping(self, tasks):
        """Map each saved task number to its task name and JSON information."""
        return {
            task["info_json"]["task_num"]: {"task": task["task"], "info_json": task["info_json"]}
            for task in tasks
        }

    def prepare_offloaded_tasks_for_prompt(self, tasks):
        """Format numbered tasks and their progress as text for the LLM."""
        task_number_mapping = self.prepare_task_number_mapping(tasks)
        if not task_number_mapping:
            raise ValueError("No offloaded tasks are saved for this human input. Describe the human input first.")
        lines = ["Include every task below exactly once using its task_num."]
        for number, task in sorted(task_number_mapping.items()):
            lines.append(f"Task {number}: {task['task']}")
            for step in task["info_json"]["steps"]:
                lines.append(f"  Progress: {step['task_update']}")
        return "\n".join(lines)

    async def prepare_for_human_input_prompt(self, input):
        """Fill the human-input prompt with compact history and current content."""
        try:
            history = await self.get_recent_interaction_history(input["interaction_id"])
            history_lines = []
            for interaction in history:
                if interaction["action_type"] == "human_input":
                    label = "Human"
                    content = interaction["content"]
                elif interaction["action_type"] == "assistant_response":
                    label = "Assistant"
                    content = interaction["content"]
                else:
                    label = f"Intermediate action ({interaction['action_type']})"
                    content = await self.get_intermediate_action_summary(interaction["interaction_id"])
                history_lines.append(f"{label}: {content}")
            return HUMAN_INPUT_PROMPT.format(
                conversation_history="\n".join(history_lines),
                current_prompt=input["content"],
            )
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(f"Error preparing the human-input prompt: {e}") from e

    async def prepare_for_final_response_prompt(self, input):
        """Fill the final-response prompt from its human input, tasks, and response."""
        try:
            human_input = next(node for node in input if node["action_type"] == "human_input")
            assistant_response = next(node for node in input if node["action_type"] == "assistant_response")
            tasks = await self.get_all_offloaded_tasks(human_input["interaction_id"])
            return ASSISTANT_RESPONSE_PROMPT.format(
                original_prompt=human_input["content"],
                discovered_tasks_overview=self.prepare_offloaded_tasks_for_prompt(tasks),
                final_response=assistant_response["content"],
            )
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(f"Error preparing the final-response prompt: {e}") from e

    async def prepare_for_intermediate_step_prompt(self, input):
        """Fill the intermediate prompt from the human input and ordered actions."""
        try:
            human_input = next(node for node in input if node["action_type"] == "human_input")
            actions = [node for node in input if node["action_type"] not in {"human_input", "assistant_response"}]
            tasks = await self.get_all_offloaded_tasks(human_input["interaction_id"])
            current_action = actions[-1]
            previous_actions = []
            for action in actions[:-1]:
                summary = await self.get_intermediate_action_summary(action["interaction_id"])
                previous_actions.append(f"Intermediate action ({action['action_type']}): {summary}")
            return INTERMEDIATE_STEP_PROMPT.format(
                current_prompt=human_input["content"],
                previous_predictions=self.prepare_offloaded_tasks_for_prompt(tasks),
                previous_actions="\n".join(previous_actions),
                current_actions=f"Intermediate action ({current_action['action_type']}): {current_action['content']}",
            )
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(f"Error preparing the intermediate-step prompt: {e}") from e

    async def default_llm_func_decide_which_prompt(self, input, node_type):
        """Select the prompt and structured output class for the node type."""
        if node_type == "human_input":
            prompt = await self.prepare_for_human_input_prompt(input)
            structured_output = HumanInput
        elif node_type == "assistant_response":
            prompt = await self.prepare_for_final_response_prompt(input)
            structured_output = AssistantResponse
        else:
            prompt = await self.prepare_for_intermediate_step_prompt(input)
            structured_output = IntermediateAnalysis
        return prompt, structured_output

    async def default_llm_func(self, input, node_type):
        """Prepare the node's prompt and call the LLM with its structured output class."""
        prompt, structured_output = await self.default_llm_func_decide_which_prompt(input, node_type)
        interaction_ids = [input["interaction_id"]] if node_type == "human_input" else [
            node["interaction_id"] for node in input
        ]
        try:
            response, total_tokens, input_tokens, output_tokens = await self.language_model.generate(
                prompt, structuredInput=structured_output
            )
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(
                f"LLM call failed for {node_type}, interactions {interaction_ids}: {e}"
            ) from e
        try:
            await self.update_offloaded_tasks_from_llm(input, node_type, response)
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(
                f"LLM output processing failed for {node_type}, interactions {interaction_ids}: {e}"
            ) from e
        return response, total_tokens, input_tokens, output_tokens


    async def describe_interaction(self, conversation_id, interaction_id, custom_prompt_func):
        """Await the custom callback with the interaction dictionary and save its description."""
        self._require_open_connection()
        try:
            async with self.conn.execute(
                "SELECT * FROM interaction WHERE conversation_id = ? AND interaction_id = ?",
                (conversation_id, interaction_id),
            ) as cursor:
                row = await cursor.fetchone()
                columns = [column[0] for column in cursor.description]
            if row is None:
                raise ValueError("Interaction does not exist in this conversation.")
            description = await custom_prompt_func(dict(zip(columns, row)))
            if not isinstance(description, str):
                raise TypeError("custom_prompt_func must return a description string.")
            await self.add_llm_interaction_description(interaction_id, conversation_id, description)
            return description
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(f"Error in describe_interaction: {e}") from e

    async def embed_queued_descriptions(self, batch_size=1000, verbose=True):
        """Embed queued descriptions; add_embedding marks each successful row as embedded."""
        self._require_open_connection()
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")
        descriptions = await self.get_all_interactions_waiting_embedding()
        for start in range(0, len(descriptions), batch_size):
            batch = descriptions[start:start + batch_size]
            await tqdm_asyncio.gather(
                *(self.add_embedding(
                    table="interaction_description",
                    content=description["description"],
                    pk_hash=description["interaction_id"],
                ) for description in batch),
                desc="Embedding interaction descriptions",
                disable=not verbose,
            )

    ############################################################
    #   Remove Functions                                     #
    ############################################################
    async def remove_conversation(self, conversation_id) -> None:
        """Delete a conversation and its dependent rows through schema cascades."""
        self._require_open_connection()
        async with self.lock:
            try:
                await self.conn.execute(
                    "DELETE FROM conversation WHERE conversation_id = ?",
                    (conversation_id,),
                )
                await self.conn.commit()
            except Exception as e:
                await self.conn.rollback()
                traceback.print_exc()
                raise RuntimeError(f"Error in remove_conversation: {e}") from e

    async def remove_interaction(self, interaction_id) -> None:
        """Delete an interaction; schema triggers update its conversation counts."""
        self._require_open_connection()
        async with self.lock:
            try:
                await self.conn.execute(
                    "DELETE FROM interaction WHERE interaction_id = ?",
                    (interaction_id,),
                )
                await self.conn.commit()
            except Exception as e:
                await self.conn.rollback()
                traceback.print_exc()
                raise RuntimeError(f"Error in remove_interaction: {e}") from e

    async def remove_action(self, action_id) -> None:
        """Delete the action with the supplied ID."""
        self._require_open_connection()
        async with self.lock:
            try:
                await self.conn.execute(
                    "DELETE FROM action WHERE action_id = ?",
                    (action_id,),
                )
                await self.conn.commit()
            except Exception as e:
                await self.conn.rollback()
                traceback.print_exc()
                raise RuntimeError(f"Error in remove_action: {e}") from e
