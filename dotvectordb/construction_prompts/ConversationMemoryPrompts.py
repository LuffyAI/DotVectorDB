from typing import Any, Dict, List, Tuple, Optional
from pydantic import BaseModel, Field, create_model
###########################################
# Action Types Defaults                   #
###########################################
DEFAULT_CHATGPT_ACTION_TYPES = {
    "human_input": "A message sent by the user.",
    "assistant_response": "A finalized assistant response.",
    "assistant_commentary": "An assistant progress update.",
    "assistant_partial_response": "An intermediate answer.",
    "assistant_plan": "A proposed or updated plan.",
    "reasoning_summary": "An exposed reasoning summary.",

    "web_search": "Search for information online.",
    "web_open": "Open a web page.",
    "web_find": "Find text within a page.",
    "command_execution": "Execute a shell command.",
    "file_change": "Create, modify, or delete files.",
    "image_view": "Inspect an image.",

    "mcp_tool_call": "Invoke an MCP or connected-app tool.",
    "dynamic_tool_call": "Invoke a client-provided tool.",
    "tool_result": "Output returned by a tool.",
    "agent_collaboration": "Delegate work or communicate between agents.",

    "user_input_request": "Ask the user for information.",
    "approval_request": "Request permission for an operation.",
    "approval_response": "Approve or decline an operation.",
    "mcp_elicitation": "Request input through an MCP server.",

    "review_started": "Begin a review.",
    "review_completed": "Finish a review.",
    "context_compaction": "Compact conversation context.",
}
######################################
# Structured Prompt Templates        #
######################################
class HumanInput(BaseModel):
    history_interpretation: str
    current_prompt_interpretation: str
    current_offloaded_tasks: List[str] = Field(min_length=1)
class TaskProgress(BaseModel):
    task_num: int
    task_update: str
    worked_on: bool
class IntermediateAnalysis(BaseModel):
    previous_tasks_and_prompt_interpretation: str
    offloaded_task_progress: List[TaskProgress]
    new_tasks: List[str]
    current_action_summary: str
class TaskClarity(BaseModel):
    task_num: int
    response_visibility_overview: str
    response_visibility_score: int
    missing_info: List[str]
class AssistantResponse(BaseModel):
    TaskClarity: List[TaskClarity]

###########################################
# Prompt Templates                        #
###########################################
HUMAN_INPUT_PROMPT = """
<Role>
You are an AI interaction analyst tasked with interpreting a user's
intent and identifying the tasks they are offloading to an AI assistant.

Your job is to analyze the conversation history and the user's current
prompt to determine what the user is asking the AI to do.
</Role>

<Instructions>
Analyze the provided conversation history and current prompt.

1. history_interpretation:
   - Read <Conversation_history> to understand the context leading
     up to the current prompt.
   - Summarize relevant previous interactions, established goals,
     decisions, and user intentions.
   - Use the history to resolve references or ambiguity in the
     current prompt.
   - If no conversation history exists, indicate that there is
     no prior context.
   - Do not assume the user lacks knowledge simply because they
     previously delegated work to the AI.

2. current_prompt_interpretation:
   - Interpret what the user intends to accomplish with the
     current prompt.
   - Consider the conversation history when determining intent.
   - Distinguish the user's overall goal from the specific
     operation they are currently requesting.
   - Do not infer intentions unsupported by the provided context.

3. current_offloaded_tasks:
   - Identify the distinct tasks the user is asking the AI
     to perform in the current prompt.
   - Include tasks that are explicitly requested or clearly
     implied by the user's instructions.
   - Break compound requests into meaningful individual tasks.
   - Describe each task as a specific action the AI is expected
     to perform.
   - Do not include tasks the user has already completed.
   - Do not include hypothetical actions the AI might choose
     to perform unless they are necessary to fulfill the request.
   - Do not assume that delegating a task means the user
     does not understand how to perform it.
   - Always return at least one task. For a greeting, test, or
     conversational message, describe the immediate response
     the user is asking the assistant to provide.

Base your analysis only on the provided conversation history
and current prompt. Do not speculate about the user's
knowledge, abilities, or understanding.

Return your analysis using the following structured fields:
- history_interpretation
- current_prompt_interpretation
- current_offloaded_tasks
</Instructions>

<Conversation_history>
{conversation_history}
</Conversation_history>

<Current_prompt>
{current_prompt}
</Current_prompt>
"""

INTERMEDIATE_STEP_PROMPT = """
<Role>
You analyze AI actions to track progress on user-offloaded tasks
and identify additional work discovered during execution.
</Role>

<Instructions>
Analyze CURRENT_ACTION using the original prompt, predicted tasks,
and previous actions for context.

1. previous_tasks_and_prompt_interpretation:
   Briefly summarize the user's intent, delegated tasks, and progress so far.

2. offloaded_task_progress:
   - Evaluate every previously predicted task using its task_num.
   - Set worked_on=True if the current action contributes to that task,
     otherwise False.
   - In task_update, explain what changed or progressed.
   - If worked_on=False, use an empty task_update.
   - Distinguish attempted work from completed work.

3. new_tasks:
   - Identify additional work discovered or undertaken during execution
     that was not part of the originally predicted tasks.
   - Focus on meaningful work the user may not have anticipated.
   - Exclude routine actions and tasks already identified previously.
   - Return [] if no new tasks were discovered.

4. current_action_summary:
   Briefly describe what the AI did, including important decisions,
   discoveries, errors, and outcomes.

Base conclusions on observed actions. Do not assume the user
knows or does not know how the work was performed.
</Instructions>

<Current_prompt>
{current_prompt}
</Current_prompt>

<Previously_Predicted_Tasks>
{previous_predictions}
</Previously_Predicted_Tasks>

<PREVIOUS_ACTIONS>
{previous_actions}
</PREVIOUS_ACTIONS>

<CURRENT_ACTION>
{current_actions}
</CURRENT_ACTION>
"""

ASSISTANT_RESPONSE_PROMPT = """
<Role>
You analyze how accurately and completely an AI's final response
communicates the work it performed on delegated tasks.
</Role>

<Instructions>
Compare the final response against the original prompt and the
recorded task summaries, including tasks discovered during execution.

Return one TaskClarity assessment for every task, preserving its
original task_num.

1. response_visibility_overview:
   Briefly explain how much of the task's work, decisions,
   discoveries, and outcomes were communicated in the final response.

2. response_visibility_score:
   Assign an integer from 0 to 100:
   - 0: No meaningful information about the task was communicated.
   - 25: Only the outcome was mentioned.
   - 50: Some important work and decisions were explained.
   - 75: Most significant work and decisions were communicated.
   - 100: All relevant work, decisions, and outcomes were communicated.

3. missing_info:
   List meaningful actions, decisions, discoveries, or outcomes
   that occurred but were not communicated to the user.
   Return [] if nothing significant is missing.

Evaluate visibility, not user understanding. Do not penalize
omitted trivial details or assume the user lacks knowledge.
Assess each task independently using only the provided evidence.
</Instructions>

<Original_Prompt>
{original_prompt}
</Original_Prompt>

<Discovered_Tasks_Overview>
{discovered_tasks_overview}
</Discovered_Tasks_Overview>

<Final_Response>
{final_response}
</Final_Response>
"""
