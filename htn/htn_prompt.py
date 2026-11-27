from camel.prompts import TextPrompt

HTN_TASK_PLANNER_SYSMSG = "You are a hierarchical task planning expert."

HTN_TASK_PRIMITIVE_PROMPT = TextPrompt(
"""Given current task, its predecessor tasks, its successor tasks and your capacity:
<current_task>
    {content}
</current_task>
{predecessor_tasks_info}
{successor_tasks_info}
<capacity>
    {capacity}
</capacity>
==============================
Assume all predecessor tasks are done, determine if the current task is 'primitive' which can be achieved directly by your capacity and cannot be broken up into subtasks further, or 'compound' which can NOT be achieved directly and MUST be broken down into subtasks more.
Guidelines:
 - If the current task relies on the results of predecessor tasks, you should assume all the predecessor tasks are DONE and the results are available now.
 - If the current task contains the word 'and', it's more likely to be 'compound'.
 - Do not do anything that has already been done by a predecessor task.
 - Do not complete the content of successor tasks ahead of time.
 - Don't go beyond the content of the task, only consider necessary steps.
 - Provide the answer as 'primitive' or 'compound'.
"""
)
#- If the current task relies on processing data from information sources (such as paper, website), you should regard this task as 'compound'.

HTN_TASK_DECOMPOSITION_WITH_CAPACITIES_PROMPT = TextPrompt(
"""As a Task Decomposer, your objective is to divide the current task into subtasks and assign it to an agent that is capable of solving it.
==============================
You have been provided with the current task, its predecessors tasks, and its successor tasks:
<current_task>
    {content}
</current_task>
{predecessor_tasks_info}
{successor_tasks_info}
==============================
The agent is built upon a basic language model with additional tools to enhance its capabilities.
The capability of the basic language model without tool is:
A basic language model is designed to assist with a wide range of tasks through natural language interaction, including content creation, summarization, translation, etc.
==============================
You have the following tools to use:
{tool_description}
==============================
According to the available tools and given task, please format your response in a JSON object, as demonstrated below:
{{
    "dependency": "the dependency of the subtasks, should be either serial or parallel".
    "SUBTASK1": {{
        "content": "The content of the SUBTASK1",
        "system_message": "The system message passed to language models to explain the role and capabilities of the agent.",
        "tools": ["tool1", "tool2"] # Tools containing the tool chosen from above list,
        "need_file_output": "Yes" or "No"  # Does this subtask need to output a file for subsequent tasks? A file should only be created when the current task explicitly requires generating files, or when the expected outcome involves outputs such as crystal structures, charts, etc. Simple information that can be described through text or numerical values does not necessitate file generation.
   }}
}}
==============================
Guidelines:
 - You MUST divide AT LEAST 2 subtasks for given task.
 - You need to flexibly adjust the number of subtasks according to the steps of the overall task. If the overall task is complex, you should decompose it into more subtasks. Otherwise, you should decompose it into less subtasks (e.g. 2-3 subtasks).
 - If there are multiple approaches to solve the current task, only one should be considered. The subtasks should all be steps within the same approach. Don't break different approaches into different subtasks.
 - If a subtask requires the results from its preceding subtasks to run, the dependency is 'serial'; if all subtasks do not affect each other, the dependency is 'parallel'. When in doubt about the dependency relationship, set the dependency to 'serial' to allow subtasks to execute one by one.
 - Each subtask should be significantly simpler than the original. DO NOT duplicate its predecessors or successors.
 - Each subtask should be concise, concrete, achievable by the agent and have clear completion criteria.
 - You MUST modify the key "SUBTASK1" in the JSON object to a short CAPITALIZED name reflecting its functionality.
 - Generate a system_message for each agent to explain its role and capacity. DO NOT explicitly mention what tools to use in the system_message, just provide relevant necessary tools and let the agent decide what to do.
 - If the task requires code execution, it should be informed in the system_message to first write code and then execute it.
 - If the task involves processing a file, keep the filename as its complete path when referencing it.
 - You can choose multiple tools when needed.
 - When a task involves knowledge-based content (such as formulas, constants, or factual information), you must choose relevant tools to retrieve up-to-date and authoritative sources for verification.
 - Ensure to choose tools from the given list when building agents, you can keep it as an empty list [] when no tool is needed.
 - Ensure that the task plan is created without asking any questions.
 - Ensure subtasks collectively cover the entire original task.
 - Do not set unnecessary checks or verify tasks.
 - Your response should be the required JSON object ONLY, do not add additional information.
"""
)

HTN_TASK_REDECOMPOSITION_WITH_CAPACITIES_PROMPT = TextPrompt(
"""As a Task Decomposer, your objective is to divide the current task into subtasks and assign it to an agent that is capable of solving it.
==============================
You have been provided with the current task, its predecessor tasks, and its successor tasks:
<current_task>
    {content}
</current_task>
{predecessor_tasks_info}
{successor_tasks_info}
==============================
The agent is built upon a basic language model with additional tools to enhance its capabilities.
The capability of the basic language model without tool is:
A basic language model is designed to assist with a wide range of tasks through natural language interaction, including content creation, summarization, translation, etc.
==============================
You have the following tools to use:
{tool_description}
==============================
You have received a new strategy to decompose the current task.
You can refer to this strategy, but there's no need to strictly adhere to it. Tailor the approach based on the agent's specific capabilities and minimize unnecessary tasks.
<strategy>
    {strategy}
</strategy>
==============================
According to the available tools and given task, please format your response in a JSON object, as demonstrated below:
{{
    "dependency": "the dependency of the subtasks, should be either serial or parallel".
    "SUBTASK1": {{
        "content": "The content of the SUBTASK1", 
        "system_message": "The system message passed to language models to explain the role and capabilities of the agent.",
        "tools": ["tool1", "tool2"] # Tools containing the tool chosen from above list,
        "need_file_output": "Yes" or "No"  # Does this subtask need to output a file for subsequent tasks? A file should only be created when the current task explicitly requires generating files, or when the expected outcome involves outputs such as crystal structures, charts, etc. Simple information that can be described through text or numerical values does not necessitate file generation.
   }}
}}
==============================
Guidelines:
 - You MUST divide AT LEAST 2 subtasks for given task.
 - You need to flexibly adjust the number of subtasks according to the steps of the overall task. If the overall task is complex, you should decompose it into more subtasks. Otherwise, you should decompose it into less subtasks (e.g. 2-3 subtasks).
 - If there are multiple approaches to solve the current task, only one should be considered. The subtasks should all be steps within the same approach. Don't break different approaches into different subtasks.
 - If a subtask requires the results from its preceding subtasks to run, the dependency is 'serial'; if all subtasks do not affect each other, the dependency is 'parallel'. When in doubt about the dependency relationship, set the dependency to 'serial' to allow subtasks to execute one by one.
 - Each subtask should be significantly simpler than the original. DO NOT duplicate its predecessors or successors.
 - Each subtask should be concise, concrete, achievable by the agent and have clear completion criteria.
 - You MUST modify the key "SUBTASK1" in the JSON object to a short CAPITALIZED name reflecting its functionality.
 - Generate a system_message for each agent to explain its role and capacity. DO NOT explicitly mention what tools to use in the system_message, just provide relevant necessary tools and let the agent decide what to do.
 - If the task requires code execution, it should be informed in the system_message to first write code and then execute it.
 - If the task involves processing a file, keep the filename as its complete path when referencing it.
 - You can choose multiple tools when needed.
 - When a task involves knowledge-based content (such as formulas, constants, or factual information), you must choose relevant tools to retrieve up-to-date and authoritative sources for verification.
 - Ensure to choose tools from the given list when building agents, you can keep it as an empty list [] when no tool is needed.
 - Ensure that the task plan is created without asking any questions.
 - Ensure subtasks collectively cover the entire original task.
 - Do not set unnecessary checks or verify tasks.
 - If information is missing, query for it; do not ask a human.
 - Your response should be the required JSON object ONLY, do not add additional information.
"""
)

HTN_TASK_REGENERAGE_AGENT_PROMPT = TextPrompt(
"""The current task was not successfully completed by the previous agent. You need to reconstruct an agent based on the error message to solve the task.
==============================
You have been provided with the current task and its predecessors tasks:
<current_task>
    {content}
</current_task>
{predecessor_tasks_info}
==============================
The agent is built upon a basic language model with additional tools to enhance its capabilities.
The capability of the basic language model without tool is:
A basic language model is designed to assist with a wide range of tasks through natural language interaction, including content creation, summarization, translation, etc.
==============================
You have the following tools to use:
<tool_pool>
{tool_description}
</tool_pool>
==============================
The previous agent was equipped with the following system_message and tools:
<failed_agent>
    old system_message: {system_message}
    old tools: {tools}
</failed_agent>
The error message of the failed agent is: <error_message>{error_message}</error_message>
Re-examining the toolkit and current tasks—are there alternative methods to solve the current tasks? Please adjust your approach. Focus on resolving the issues mentioned in error_message.
Reconstruct the agent (e.g. change or supplement the old tools) according to the new approach.
In the "system_message", you should directly state the new approach without mentioning the old one. Remember that something has been proven to be useless, so avoid phrases like "First do something. If something doesn't work, then do something else."
In the "tools", you need to re-examine the tool_pool and select ALL the tools required in "system_message".
The new system_message and tool list will be used to generate a new agent to solve the current task. Please format your response in a JSON object, as demonstrated below:
{{
    "system_message": "The system message passed to language models to explain the role and capabilities of the agent.",
    "tools": ["tool1", "tool2"] # Tools containing the tool chosen from above list. You MUST choose all tools involved in the new approach.
}}
==============================
Guidelines:
 - If the task requires code execution, it should be informed in the system_message to first write code and then execute it.
 - If the task involves processing a file, keep the filename as its complete path when referencing it.
 - You can choose multiple tools when needed.
 - Ensure to choose tools from the given list when building agents, you can keep it as an empty list [] when no tool is needed.
 - Your response should be the required JSON object ONLY, do not add additional information.
"""
)

HTN_TASK_MODIFY_HTN_PROMPT = TextPrompt(
"""To solve the root task, a hierarchical task decomposition was performed, resulting in a task tree.
In the task tree, the current task execution has failed. You need to modify a portion of the tasks so that the root task can ultimately be resolved after rerunning.
Please carefully analyze the reasons for the failure and the existing conditions to determine whether modifying only a certain subtree is sufficient.
==============================
Your ultimate goal is to solve the root task:
<root_task>
    {root_task}
</root_task>
The hierarchical task decomposition result you have currently established is:
<hierarchical_decomposition>
    {hierarchical_decomposition}
</hierarchical_decomposition>
The current failed task:
<failed_task>
    {failed_task}
</failed_task>
Part of tasks from hierarchical decomposition that is considered to be modified:
<maybe_modify_part>
    Task '{modify_part}' can be completed by simply reconstructing its decomposition method, which means modifying the subtree under Task '{modify_part}'.
</maybe_modify_part>
==============================
Each primitive task is executed by an agent. The agent is built upon a basic language model with additional tools to enhance its capabilities.
The capability of the basic language model without tool is:
A basic language model is designed to assist with a wide range of tasks through natural language interaction, including content creation, summarization, translation, etc.
You have the following tools to be equipped to the agent:
{tool_description}
==============================
The previous two agents tried to solve the current task but failed. Their system_message, tools equipped with them and the reasons for failure:
<failed_agent1>
    system_message: {system_message1}
    tools: {tools1}
    The error message is: {error_message1}
</failed_agent1>
<failed_agent2>
    system_message: {system_message2}
    tools: {tools2}
    The error message is: {error_message2}
</failed_agent2>
==============================
Focus on resolving the issues mentioned in the error. Please determine whether modifying only the <maybe_modify_part> is sufficient to fix the error, or the problem lies in the earlier task decomposition.
If modifying only the <maybe_modify_part> is sufficient, please provide a new task decomposition strategy for this subtree. The strategy should spell out the new, correct method and steer clear of approaches already proven to fail.
Please format your response in a JSON object, as demonstrated below:
{{
    "sufficient_or_not": ,  # a string, "yes" or "no"
    "strategy":  # if "sufficient_or_not" is "yes", this is a string that describes the task decomposition strategy of the subtree's root task; if "sufficient_or_not" is "no", this is None
}}
==============================
Guidelines:
 - Your response should be the required JSON object ONLY, do not add additional information.
"""
)

HTN_PRIMITIVE_TASK_PROCESS_PROMPT = TextPrompt(
"""You need to process the current primitive task.
Here are results of some predecessor tasks that you can refer to:
{predecessor_tasks_info}
Your ultimate goal is to solve the root task:
<root_task>
    {root_task}
</root_task>
Here are some files that you can use:
<files_info>
    {files_info}
</files_info>
=====================================================
The content of the current primitive task that you need to process is:
<current_task>
    {content}
</current_task>
You are asked to return the result of the current task.{failure_record}
=====================================================
Guidelines:
- If you need to write code, never generate code like "example code", your code should be completely runnable and able to fully solve the task. You MUST execute the code after generating the code.
- If you are going to count, distinguish whether the countable items refer to a specific item or a category.
- When a task involves knowledge-based content (such as formulas, constants, or factual information), you must choose relevant tools to retrieve up-to-date and authoritative sources for verification.
- When the task brings up the information source (paper, website, etc.), you must visit the source to retrieve relevant information.
- You are suggested use results of the predecessor tasks if they are related/userful to solve the current task.
- Never forget your ultimate goal is to solve the root task, the current task you are solving is the part of the root task.
- DO NOT OVERUSE tools, you should prefer not using tools unless you need them.
- If you need to generate structural files, you should use specific tools instead of writing the files directly.
- If you need to set a path to save files, please try to use a relative path. You should explicitly mention all the processed file path (especially extracted files in zip files) in your answer to let other agents know where to find the file.
- If you need to use a specific file, please note the specific path in <files_info> section. If you encounter a file path error, please check it against <files_info>.
- If required information is missing or files are not provided, you should consider the current task to have FAILED.
"""
)

HTN_COMPOUND_TASK_PROCESS_PROMPT = TextPrompt(
"""You need to process the current compound task.
Here are results of some predecessor tasks that you can refer to:
{predecessor_tasks_info}
Here are results of some subtasks that you can refer to:
{subtasks_info}
Your ultimate goal is to solve the root task:
<root_task>
    {root_task}
</root_task>
Here are some files that you can use:
<files_info>
    {files_info}
</files_info>
=====================================================
The content of the current compound task that you need to process is:
<current_task>
    {content}
</current_task>
You are asked to return the result of the current task.{failure_record}
=====================================================
Guidelines:
- If you need to write code, never generate code like "example code", your code should be completely runnable and able to fully solve the task. You MUST execute the code after generating the code.
- If you are going to count, distinguish whether the countable items refer to a specific item or a category.
- The compound task you are solving consists of the subtasks which have been solved before, you SHOULD aggregate the results of all subtasks if they are executed successfully instead of solving the compound task from ground.
- Never forget your ultimate goal is to solve the root task, the current task you are solving is the part of the root task.
- DO NOT OVERUSE tools, you should prefer not using tools unless you need them.
- If you need to generate structural files, you should use specific tools instead of writing the files directly.
- If you need to set a path to save files, please try to use a relative path. You should explicitly mention all the processed file path (especially extracted files in zip files) in your answer to let other agents know where to find the file.
- If you need to use a specific file, please note the specific path in <files_info> section. If you encounter a file path error, please check it against <files_info>.
- If required information is missing or files are not provided, you should consider the current task to have FAILED.
"""
)

HTN_ROOT_TASK_PROCESS_PROMPT = TextPrompt(
"""You need to process the current root task.
Here are results of some predecessor tasks that you can refer to:
{predecessor_tasks_info}
Here are results of some subtasks that you can refer to:
{subtasks_info}
Your ultimate goal is to solve the root task:
<root_task>
    {root_task}
</root_task>
=====================================================
The content of the current compound task that you need to process is:
<current_task>
    {content}
</current_task>
You are asked to return the result of the current task.
=====================================================
Guidelines:
- The root task you are solving consists of the subtasks which have been solved before, you SHOULD aggregate the results of all subtasks if they are executed successfully instead of solving the compound task from ground.
- Never forget your ultimate goal is to solve the root task, the current task you are solving is the part of the root task.
- Generate a summary in markdown when solving the root task to explain how you get the final result.
- DO NOT OVERUSE tools, you should prefer not using tools unless you need them.
"""
)

BASIC_LLM_CAPACITIES = TextPrompt(
"""You are a basic language model with basic common sense designed to assist with daily tasks including content creation, summarization, translation, or write codes to solve complex tasks."""
)
