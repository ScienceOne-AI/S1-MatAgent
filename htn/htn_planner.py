import asyncio
from htn.htn_prompt import *
from enum import Enum

from htn.file_manager import FileInfo, FileManager
from typing import List, Optional, Any
from camel.tasks.task import Task, TaskManager, TaskState
from camel.societies.workforce.utils import TaskResult
from camel.models import BaseModelBackend
from camel.agents import ChatAgent
from camel.logger import get_logger, set_log_level
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.toolkits import HumanToolkit
from camel.toolkits.function_tool import FunctionTool
from typing import Optional, List, Dict
from pydantic import Field
import os
import json
from pprint import pformat
import logging
import chainlit as cl

logger = get_logger(__name__)
set_log_level(logging.INFO)
file_handler = logging.FileHandler('test.log')
file_handler.setLevel(level=logging.INFO)
logger.addHandler(file_handler)

async def seed_message(content: str):
    msg = cl.Message(content=content)
    await msg.send()


class TaskResultWithFiles(TaskResult):
    r"""The result of a task."""

    files: Optional[List[Dict[str, str]]] = Field(default=[],
        description="The generated files of the task. " \
    "It can be an empty list, otherwise, each file MUST be represented as a dict containing the filename (str), purpose (str), and file_path (str).")


def check_paths_of_result(files):
    legal = []
    for file in files:
        if 'file_path' in file and os.path.exists(file['file_path']):
            legal.append(file)
    return legal


async def yield_text(text, speed = 0.001):
    i = 0
    for word in text.split(" "):
        await asyncio.sleep(speed)
        yield word + " "
    '''
    while i < len(text):
        yield text[i]
        i += 1
        await cl.sleep(speed)
    '''

def update_plan(task, failed=False):
    with open('todo.md', 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for i in range(len(lines)):
            if(task in lines[i]):
                if '- [ ]' in lines[i] or '- [X]' in lines[i]:
                    if failed:
                        lines[i] = lines[i].replace('- [ ]', '- [X]')
                    else:
                        lines[i] = lines[i].replace('- [ ]', '- [✓]')
                        lines[i] = lines[i].replace('- [X]', '- [✓]')
                #else:
                    #lines[i] = lines[i][:(4 - int(i == 0))] + ' ✅' + lines[i][(4 - int(i == 0)):]

    updated_plan = ''.join(lines)
    with open('todo.md', 'w', encoding='utf-8') as f:
        f.write(updated_plan)

    return updated_plan

def change_to_frontenf_md(plan):
    plan = plan.replace('- [X]', '- X')
    plan = plan.replace('- [✓]', '- [X]')
    return plan


def parse_llm_json_response(response_text: str) -> dict:
    """Parse JSON response from LLM, handling various formats and cleanup"""
    logger.debug(f"Parsing raw response: {response_text}")

    # Remove markdown code blocks
    if "```" in response_text:
        parts = response_text.split("```")
        for part in parts:
            if "{" in part and "}" in part:
                response_text = part
                break

    # Remove any leading/trailing non-JSON content
    start_idx = response_text.find("{")
    end_idx = response_text.rfind("}") + 1
    if start_idx != -1 and end_idx != 0:
        response_text = response_text[start_idx:end_idx]

    # Clean up common formatting issues
    response_text = response_text.replace("\n", " ")
    response_text = response_text.replace("    ", " ")
    response_text = " ".join(response_text.split())

    try:
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        logger.error(f"Initial JSON parse failed: {e}")
        # Try additional cleanup
        response_text = response_text.replace("\\", "")
        response_text = response_text.replace('""', '"')
        return json.loads(response_text)


async def modify_subtree_todo(tree_root_task, new_subtree, step=None):
    def _extract_subtree(todo_content, target_task):
        """
        Extract the subtree for a specified task

        Args:
            todo_content: Original todo.md content
            target_task: Target task content

        Returns:
            Subtree text
        """
        lines = todo_content.split('\n')
        result_lines = []
        in_subtree = False
        base_indent = 0

        for line in lines:
            # Check if target task is found
            if target_task in line:
                in_subtree = True
                base_indent = len(line) - len(line.lstrip())
                result_lines.append(line)
                continue

            if in_subtree:
                current_indent = len(line) - len(line.lstrip())
                # Stop extraction when encountering same-level or higher-level tasks
                if line.strip() and current_indent <= base_indent and f"**" in line and target_task not in line:
                    break
                result_lines.append(line)

        return '\n'.join(result_lines).strip()

    with open('todo.md', 'r', encoding='utf-8') as f:
        content = f.read()
    if tree_root_task.name == 'root_task':
        content = new_subtree
    else:
        content = content.replace('[✓]', '[ ]')
        content = content.replace('[X]', '[ ]')
        old_subtree = _extract_subtree(content, tree_root_task.content)
        logger.info(f"Replace old subtree:\n {old_subtree} \nwith new subtree: \n{new_subtree.strip()}")
        if step is not None:
            await step.stream_token(f"Replace old subtree:\n {old_subtree} \nwith new subtree: \n{new_subtree.strip()}")
        content = content.replace(old_subtree, new_subtree.strip())
    with open('todo.md', 'w', encoding='utf-8') as f:
        f.write(content)
    return content

class HTNTaskState(str, Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    DELETED = "DELETED"

    @classmethod
    def states(cls):
        return [s.value for s in cls]

class HTNTask(Task):
    name: Optional[str] = None
    task_type: Optional[str] = None
    agent: Optional[dict] = None
    need_file_output: Optional[str] = None
    state: HTNTaskState = "PENDING"
    level: int = 0
    dependency: Optional[str] = None  # serial or parallel
    predecessors: list = Field(default_factory=list)
    successors: list = Field(default_factory=list)
    cl_task: Any = None

    def __init__(self,
            content: str,
            id: str = "",
            name: Optional[str] = None,
            task_type: Optional[str] = None,
            agent: Optional[dict] = None,
            need_file_output: Optional[str] = None,
            state: HTNTaskState = "PENDING",
            level: int = 0,
            dependency: Optional[str] = None,
            predecessors: Optional[list] = None,
            successors: Optional[list] = None
        ):
        super().__init__(id=id, content=content)
        self.name = name
        self.task_type = task_type
        self.agent = agent
        self.need_file_output = True if need_file_output == 'Yes' else False
        self.state = state
        self.level = level
        self.dependency = dependency
        self.predecessors = list(predecessors) if predecessors is not None else []
        self.successors = list(successors) if successors is not None else []
        if(int(os.environ.get('START_CHAINLIT', 0))):
            self.cl_task=cl.Task(title=self.name, status=cl.TaskStatus.READY)


    def reset(self):
        r"""Reset Task to initial state."""
        self.state = (
            HTNTaskState.PENDING
        )
        self.result = ""


    async def is_task_primitive(self, planning_agent: Optional[ChatAgent] = None) -> bool:
        r"""Determine is the given task is primitive task
        Args:
            planning_agent (ChatAgent): The planning agent.
        Returns:
            is_primitive (Boolean): Whether the task is primitive.
        """
        if(self.task_type is None):
            msg = HTN_TASK_PRIMITIVE_PROMPT.format(
                content=self.content,
                predecessor_tasks_info=self.get_tasks_info('predecessor'),
                successor_tasks_info=self.get_tasks_info('successor'),
                capacity=self.agent['system_message']
            )
            response = await planning_agent.astep(msg)
            response = response.msg.content.lower()
            self.task_type = 'primitive' if 'primitive' in response else 'compound'
        return self.task_type == 'primitive'

    async def adecompose(
        self,
        planning_agent: Optional[ChatAgent] = None,
        tool_description: Optional[str] = 'No Avaliable Tools',
        strategy: Optional[str] = None
    ) -> List["HTNTask"]:
        r"""Decompose a task to a list of sub-tasks. It can be used for data
        generation and planner of agent.

        Args:
            planning_agent (ChatAgent): The planning agent.
        Returns:
            List[Task]: A list of tasks which are :obj:`Task` instances.
        """
        if strategy is None:
            msg = HTN_TASK_DECOMPOSITION_WITH_CAPACITIES_PROMPT.format(
                content=self.content,
                predecessor_tasks_info=self.get_tasks_info('predecessor'),
                successor_tasks_info=self.get_tasks_info('successor'),
                tool_description=tool_description,
            )
        else:
            msg = HTN_TASK_REDECOMPOSITION_WITH_CAPACITIES_PROMPT.format(
                content=self.content,
                predecessor_tasks_info=self.get_tasks_info('predecessor'),
                successor_tasks_info=self.get_tasks_info('successor'),
                tool_description=tool_description,
                strategy=strategy
            )
        response = await planning_agent.astep(msg)
        format_response = parse_llm_json_response(response.msg.content)
        subtasks = []
        dependency = format_response['dependency']
        predecessors = self.predecessors
        successors = self.successors
        for i, (task_name, task_content) in enumerate(
            [(key, value) for key, value in format_response.items() if key != 'dependency']
        ):
            if (i >= 1 and dependency == 'serial'):
                predecessors.append(subtasks[-1])
            # 'functions.'
            for tool_i in range(len(task_content['tools'])):
                tool = task_content['tools'][tool_i]
                if '.' in tool:
                    task_content['tools'][tool_i] = tool.split('.')[1]

            subtask = HTNTask(id=f"{self.id}.{i}", predecessors=predecessors.copy(), successors=successors.copy(), name= task_name, content=task_content['content'], level=self.level+1, agent={'system_message': task_content['system_message'], 'tools': task_content['tools']}, need_file_output = task_content['need_file_output'])
            subtasks.append(subtask)

        if dependency == 'parallel':
            self.predecessors += subtasks
        else:
            self.predecessors.append(subtasks[-1])

        for i, subtask in enumerate(subtasks):
            if (i < len(subtasks) - 1):
                subtask.successors = subtasks[i+1:] + subtask.successors

        self.dependency = dependency
        for task in subtasks:
            task.additional_info = self.additional_info
        return subtasks

    def get_tasks_info(self, task_type: str):
        assert task_type in ['predecessor', 'successor', 'subtask']
        if(task_type == 'predecessor'):
            tasks = self.predecessors
            task_tag = 'predecessor_task'
        elif(task_type == 'successor'):
            tasks = self.successors
            task_tag = 'successor_task'
        else:
            tasks = self.subtasks
            task_tag = 'subtask'

        if (len(tasks)):
            tasks_info = [
                f"<{task_tag}>\n    <id>{task.id}</id>\n    <content>{task.content}</content>\n    <result>{task.result}</result>\n</{task_tag}>" if task.result and task.state == HTNTaskState.DONE else
                f"<{task_tag}>\n    <id>{task.id}</id>\n    <content>{task.content}</content>\n</{task_tag}>"
                for task in tasks
            ]
            tasks_info = "\n".join(tasks_info)
        else:
            tasks_info = f'<{task_tag}>None</{task_tag}>'
        return tasks_info

class HTN:
    r"""Hierarchical Task Network is used to manage tasks.

        Args:
            task (HTNTask): The root Task.
            model (BaseModelBackend): The planning model.
            max_depth (int): The maximum depth of the hierarchy.
        """
    def __init__(self, task: str, planning_model: BaseModelBackend, tools: List[FunctionTool], file_manager: Optional[FileManager]=None, answerer_model: BaseModelBackend=None, max_depth: int=2, root_task_prompt: str=HTN_ROOT_TASK_PROCESS_PROMPT):
        self.root_task_prompt: str = root_task_prompt
        self.max_depth: int = max_depth
        self.planning_agent: ChatAgent = ChatAgent(HTN_TASK_PLANNER_SYSMSG, model=planning_model, tools=[*HumanToolkit().get_tools()])
        self.root_task: HTNTask = HTNTask(name='root_task', content=task, agent={'system_message': BASIC_LLM_CAPACITIES, 'tools': [tool.openai_tool_schema['function']['name'] for tool in tools]})
        self.task_manager: TaskManager = TaskManager(self.root_task)
        self.file_manager: FileManager = file_manager if file_manager is not None else FileManager()
        if(int(os.environ.get('START_CHAINLIT', 0))):

            self.cl_task_list = cl.TaskList()
            self.cl_task_list.status = "Running..."
        if(answerer_model):
            self.answerer_agent = ChatAgent(
                system_message="You are a helpful assistant that can answer questions and provide final answers.",
                model=answerer_model
            )
        else:
            self.answerer_agent = None
        self.tools: List[FunctionTool] = tools
        self.lock: asyncio.Lock = asyncio.Lock()


    async def get_final_answer(self):
        self.answerer_agent.reset()

        subtask_info = ""
        for subtask in self.root_task.subtasks:
            subtask_info += f"Subtask {subtask.id}: {subtask.content}\n"
            subtask_info += f"Subtask {subtask.id} result: {subtask.result}\n\n"

        prompt = f"""
        I am solving a question and have obtained the primary answer.
        <question>
        {self.root_task.content}
        </question>
        <primary_answer>
        {self.root_task.result}
        </primary_answer>

        Now, I have solved the question by decomposing it into several subtasks, the subtask information is as follows:
        <subtask_info>
        {subtask_info}
        </subtask_info>

        Now, I need you to determine the final answer. Do not try to solve the question, just pay attention to ONLY the format in which the answer is presented. DO NOT CHANGE THE MEANING OF THE PRIMARY ANSWER.
        You should first analyze the answer format required by the question and then output the final answer that meets the format requirements. 
        Here are the requirements for the final answer:
        <requirements>
        The final answer must be output exactly in the format specified by the question. The final answer should be a number OR as few words as possible OR a comma separated list of numbers and/or strings.
        If you are asked for a number, don't use comma to write your number neither use units such as $ or percent sign unless specified otherwise. Numbers do not need to be written as words, but as digits.
        If you are asked for a string, don't use articles, neither abbreviations (e.g. for cities), and write the digits in plain text unless specified otherwise. In most times, the final string is as concise as possible (e.g. citation number -> citations)
        If you are asked for a comma separated list, apply the above rules depending of whether the element to be put in the list is a number or a string.
        </requirements>

        Please output with the final answer according to the requirements without any other text. If the primary answer is already a final answer with the correct format, just output the primary answer.
        """

        resp = self.answerer_agent.step(prompt)
        return resp.msg.content


    async def build_htn(self):
        if(int(os.environ.get('START_CHAINLIT', 0))):

            async with cl.Step(name="Building HTN..", type="htn", default_open=True, show_input=False) as step:
                # generate agents accordingly binding to task

                await step.stream_token(
                    f"🚀 Building **Hierarchical Task Network (HTN)** for task planning.",
                )
                logger.info(f"⏳ Start Decomposing {self.root_task.id}: {self.root_task.content}")
                markdown_plan = await self.decompose_task(self.root_task, 0, self.max_depth, '')
                logger.info(f"✅ Finished Task Decomposition")
                logger.info(f"📝 Plan Created\n\n{markdown_plan}")
                with open('todo.md', 'w', encoding='utf-8') as f:
                    f.write(markdown_plan)

                name = '📝 Plan Created: todo.md'
                element = cl.Text(name=name, content=markdown_plan, display="side")
                await cl.Message(
                    content = name,
                    elements = [element]
                ).send()

                step.output = markdown_plan
        else:
            logger.info(f"⏳ Start Decomposing {self.root_task.id}: {self.root_task.content}")
            markdown_plan = await self.decompose_task(self.root_task, 0, self.max_depth, '')
            logger.info(f"✅ Finished Task Decomposition")
            logger.info(f"📝 Plan Created\n\n{markdown_plan}")
            with open('todo.md', 'w', encoding='utf-8') as f:
                f.write(markdown_plan)

    async def decompose_task(self, task:HTNTask, cur_depth, max_depth, markdown_plan:str, strategy: Optional[str] = None):
        if(int(os.environ.get('START_CHAINLIT', 0))):

            async with cl.Step(name=f"Start decomposing {task.name}", type="decomposition", default_open=True, show_input=False) as step:
                self.planning_agent.reset()
                if (cur_depth == 0):
                    markdown_plan += f"{'#' * (cur_depth + 3)} **{task.content}**"
                    markdown_plan += '\n\n' if (cur_depth == 0) else '\n'
                else:
                    markdown_plan += f"{'  ' * (cur_depth - 1)}- [ ] **{task.name}**: {task.content}\n"
                if(cur_depth >= max_depth or await task.is_task_primitive(self.planning_agent)):
                    task.task_type = 'primitive'
                    return markdown_plan
                else:
                    self.planning_agent.reset()

                    tool_description = ""
                    for tool in self.tools:
                        tool_description += f"{tool.openai_tool_schema['function']['name']}: {tool.openai_tool_schema['function']['description']}\n"

                    subtasks = await task.adecompose(planning_agent=self.planning_agent, tool_description=tool_description, strategy=strategy)
                    await self.cl_task_list.send()
                    self.task_manager.add_tasks(subtasks)
                    for subtask in subtasks:
                        logger.info(f"🧾 Subtask {subtask.id}: {subtask.content}")
                        task.add_subtask(subtask)
                        await self.cl_task_list.add_task(subtask.cl_task)
                    logger.info(f"They are {task.dependency}")

                    for subtask in subtasks:
                        markdown_plan = await self.decompose_task(subtask, cur_depth+1, max_depth, markdown_plan)
                    #task.markdown_plan = markdown_plan
                return markdown_plan
        else:
            self.planning_agent.reset()
            if (cur_depth == 0):
                markdown_plan += f"{'#' * (cur_depth + 3)} **{task.content}**"
                markdown_plan += '\n\n' if (cur_depth == 0) else '\n'
            else:
                markdown_plan += f"{'  ' * (cur_depth - 1)}- [ ] **{task.name}**: {task.content}\n"
            if(cur_depth >= max_depth or await task.is_task_primitive(self.planning_agent)):
                task.task_type = 'primitive'
                return markdown_plan
            else:
                self.planning_agent.reset()

                tool_description = ""
                for tool in self.tools:
                    tool_description += f"{tool.openai_tool_schema['function']['name']}:\n<{tool.openai_tool_schema['function']['name']}>\n{tool.openai_tool_schema['function']['description']}\n</{tool.openai_tool_schema['function']['name']}>\n"

                subtasks = await task.adecompose(planning_agent=self.planning_agent, tool_description=tool_description, strategy=strategy)
                self.task_manager.add_tasks(subtasks)
                for subtask in subtasks:
                    logger.info(f"🧾 Subtask {subtask.id}: {subtask.content}")
                    task.add_subtask(subtask)
                logger.info(f"They are {task.dependency}")

                for subtask in subtasks:
                    markdown_plan = await self.decompose_task(subtask, cur_depth+1, max_depth, markdown_plan)
            return markdown_plan

    def remove_subtree(self, tree_root_task:HTNTask):
        for subt in tree_root_task.subtasks:
            self.task_manager.tasks.remove(subt)
            del self.task_manager.task_map[subt.id]
            for t in self.task_manager.tasks:
                t.predecessors = [tt for tt in t.predecessors if tt.content != subt.content]
        for t in tree_root_task.subtasks:
            self.remove_subtree(t)
        tree_root_task.subtasks = []

    def stop_early(self, task:HTNTask):
        found_task = False
        for t in self.task_manager.tasks:
            if t.state == HTNTaskState.DELETED:
                logger.info(f"! Task ({task.id}: {task.name}) stop because the failure of Task ({t.id}: {t.name}).")
                return True
            if t.content == task.content:
                found_task = True
        if not found_task:
            logger.info(f"! Task ({task.id}: {task.name}) stop because it has been deleted.")
            return True
        return False

    async def htn_planning(self, task:HTNTask) -> str:
        # start planning on task
        #logger.info(f'start planning {task.id}: {task.name}')

        task.set_state(HTNTaskState.OPEN)

        if(task.task_type == 'compound'):
            if(task.dependency == 'serial'):
                for subtask in task.subtasks:
                    result = await self.htn_planning(subtask)
                    if result in ('Replanning', 'Fatal error!', 'Stop'):
                        return result
            else:
                async with asyncio.TaskGroup() as tg:
                    process = []
                    for subtask in task.subtasks:
                        t = tg.create_task(self.htn_planning(subtask))
                        process.append(t)
                for status in ('Fatal error!', 'Stop', 'Replanning'):
                    if status in [t.result() for t in process]:
                        return status

        # aggregating predecessors
        while(True):
            # wait for predecessors DONE
            is_predecessors_done = True
            for predecessor in task.predecessors:
                if(predecessor.state in ['OPEN', 'RUNNING', 'PENDING', 'FAILED']):
                    is_predecessors_done = False
                elif self.stop_early(predecessor):
                    return 'Replanning'
            if(is_predecessors_done):
                break
            await asyncio.sleep(0)
        if(int(os.environ.get('START_CHAINLIT', 0))):
            result = await self.execute_task_cl(task)
        else:
            result = await self.execute_task(task)

        if self.stop_early(task):
            return 'Replanning'

        if(not task.parent and self.answerer_agent):
            result.content = await self.get_final_answer()

        if(result.failed):
            logger.info(f"❌ Task {task.id}: {task.name} failed. Attempting to retry...")
            logger.info(f"Error message: {result.content}")

            # 1. First retry the same agent with error message
            try:
                if(int(os.environ.get('START_CHAINLIT', 0))):
                    await seed_message(f"🔁 Retry {task.name} with the same agent...")
                    result = await self.execute_task_cl(task, result.content)
                else:
                    result = await self.execute_task(task, result.content)

                if self.stop_early(task):
                    return 'Replanning'

                if not result.failed:
                    task.update_result(result.content)
                    return result.content

                logger.info(f"❌ Task {task.id}: {task.name} failed. Attempting to adjust agent and then retry...")
                logger.info(f"Error message: {result.content}")
                # 2. Try to generate a completely new agent with adjusted system_message and tools
                error_message = result.content

                # Create tool descriptions for the agent
                tool_description = ""
                for tool in self.tools:
                    tool_description += f"{tool.openai_tool_schema['function']['name']}:\n<{tool.openai_tool_schema['function']['name']}>\n{tool.openai_tool_schema['function']['description']}\n</{tool.openai_tool_schema['function']['name']}>\n"


                ori_system_message=task.agent['system_message'].replace('\n', ' ')
                ori_tools=task.agent['tools']

                msg =HTN_TASK_REGENERAGE_AGENT_PROMPT.format(
                    content=task.content,
                    predecessor_tasks_info=task.get_tasks_info('predecessor'),
                    tool_description=tool_description,
                    system_message=ori_system_message,
                    tools=ori_tools,
                    error_message=error_message,
                )

                if self.stop_early(task):
                    return 'Replanning'
                if(int(os.environ.get('START_CHAINLIT', 0))):
                    async with cl.Step(name=f"🤖 Regenerated agent for {task.name}", type="agent", default_open=True, show_input=False, language="json") as step:
                        response = await self.planning_agent.astep(msg)
                        format_response = parse_llm_json_response(response.msg.content)
                        task.agent['system_message'] = format_response.get('system_message', '')
                        tmp_tools = format_response.get('tools', [])
                        task.agent['tools'] = []
                        # 'functions.'
                        for tool in tmp_tools:
                            if '.' in tool:
                                tool = tool.split('.')[1]
                            if tool in [t.openai_tool_schema['function']['name'] for t in self.tools]:
                                task.agent['tools'].append(tool)

                        agent_info = {"🧾 task": task.content, '💬 sys_msg': task.agent['system_message'], '⚒️ tools': task.agent['tools']}
                        async for text in yield_text(json.dumps(agent_info, ensure_ascii=False, indent=4), speed=1e-2):
                            await step.stream_token(text)

                else:
                    response = await self.planning_agent.astep(msg)
                    format_response = parse_llm_json_response(response.msg.content)
                    task.agent['system_message'] = format_response.get('system_message', '')
                    tmp_tools = format_response.get('tools', [])
                    task.agent['tools'] = []
                    # 'functions.'
                    for tool in tmp_tools:
                        if '.' in tool:
                            tool = tool.split('.')[1]
                        if tool in [t.openai_tool_schema['function']['name'] for t in self.tools]:
                            task.agent['tools'].append(tool)

                logger.info(f"""🤖 Generating a new agent for task {task.id}:
                            system_message: {task.agent['system_message']}
                            tools: {task.agent['tools']}""")
                # Re-execute the task with adjusted agent
                logger.info(f"🔄 Retrying task {task.id} with adjusted agent...")
                if(int(os.environ.get('START_CHAINLIT', 0))):
                    await seed_message(f"🔄 Retrying {task.name} with the adjusted agent...")
                    retry_result = await self.execute_task_cl(task)
                else:
                    retry_result = await self.execute_task(task)

                if self.stop_early(task):
                    return 'Replanning'

                # If retry succeeded, update task result and return
                if not retry_result.failed:
                    task.update_result(retry_result.content)
                    return retry_result.content
            except Exception as e:
                logger.error(f"Error during task retry: {e}")
                task.set_state(HTNTaskState.DELETED)
                return "Fatal error!"
            async with self.lock:
                try:
                    if self.stop_early(task):
                        return 'Replanning'

                    logger.info(f"❌ Retry for task {task.id} also failed. Regenerating HTN plan...")
                    logger.info(f"Error message: {result.content}")
                    task.set_state(HTNTaskState.DELETED)
                    # 3. If all retry attempts fail, modify the HTN plan
                    todo_content = ''
                    with open('todo.md', 'r', encoding='utf-8') as f:
                        todo_content = f.read()


                    if int(os.environ.get('START_CHAINLIT', 0)):
                        step = cl.Step(name=f"🔄 HTN modification", type="replan", default_open=True, show_input=False, language="json")
                        await step.__aenter__()
                    t = task.parent or task
                    while t is not None:
                        msg = HTN_TASK_MODIFY_HTN_PROMPT.format(
                            root_task=self.root_task.content,
                            hierarchical_decomposition=todo_content,
                            failed_task=task.content,
                            modify_part=t.content,
                            tool_description=tool_description,
                            system_message1=ori_system_message,
                            tools1=ori_tools,
                            error_message1=error_message,
                            system_message2=task.agent['system_message'].replace('\n', ' '),
                            tools2=task.agent['tools'],
                            error_message2=retry_result.content,
                        )
                        self.planning_agent.reset()
                        response = await self.planning_agent.astep(msg)

                        format_response = parse_llm_json_response(response.msg.content)

                        sufficient_or_not = format_response.get('sufficient_or_not', 'no')
                        strategy = format_response.get('strategy', None)
                        logger.info(f"""Rebuild the subtree rooted at task {t.id}:
                                sufficient_or_not: {sufficient_or_not}
                                new strategy: {strategy}""")
                        if int(os.environ.get('START_CHAINLIT', 0)):
                            await step.stream_token(f"""Rebuild the subtree rooted at task {t.id}:
                                sufficient_or_not: {sufficient_or_not}
                                new strategy: {strategy}""")
                        if sufficient_or_not == 'yes' or t.parent is None:
                            if sufficient_or_not == 'no' and t.parent is None:
                                logger.warning(f"The root task appears to be unachievable!")
                            self.remove_subtree(t)
                            t.task_type = 'compound'
                            subtree_md = await self.decompose_task(t, t.level, self.max_depth, '', strategy)
                            if int(os.environ.get('START_CHAINLIT', 0)):
                                md = await modify_subtree_todo(t, subtree_md, step)
                            else:
                                md = await modify_subtree_todo(t, subtree_md)
                            logger.info(f"📝Plan Rebuild\n\n{md}")

                            if int(os.environ.get('START_CHAINLIT', 0)):
                                name = '📝 Plan Rebuild: todo.md'
                                element = cl.Text(name=name, content=change_to_frontenf_md(md), display="side")
                                await cl.Message(
                                    content=name,
                                    elements=[element]
                                ).send()
                                self.cl_task_list.status = "Replanning..."
                                await self.cl_task_list.send()
                            break
                        else:
                            t = t.parent
                    for t in self.task_manager.tasks:
                        t.reset()
                    # Re-execute the task with adjusted agent
                    logger.info(f"🔄 HTN modification completed. Ready for replanning.")
                    if(int(os.environ.get('START_CHAINLIT', 0))):
                        await step.__aexit__(None, None, None)
                        await seed_message("🔄 HTN modification completed. Ready for replanning.")
                    return "Replanning"
                except Exception as e:
                    logger.error(f"Error during HTN modification: {e}")
                    task.set_state(HTNTaskState.DELETED)
                    return "Fatal error!"

        else:
            task.update_result(result.content)
            return result.content

    async def execute_task(self, task:HTNTask, error_message:str=None) -> TaskResultWithFiles:
        logger.info(f'🚀 Start executing{task.id}: {task.name}')
        task.set_state(HTNTaskState.RUNNING)
        predecessor_tasks_info = task.get_tasks_info('predecessor')

        if(task.parent):
            if(task.task_type == 'primitive'):
                prompt = HTN_PRIMITIVE_TASK_PROCESS_PROMPT.format(
                    content=task.content,
                    predecessor_tasks_info=predecessor_tasks_info,
                    root_task=self.root_task.content,
                    files_info=self.file_manager.list_all_files(),
                    failure_record=f" The previous execution failed. Here's another chance.\n<failure_record>\n {error_message}\n</failure_record>\n" if error_message else ""
                )
            elif(task.task_type == 'compound'):
                prompt = HTN_COMPOUND_TASK_PROCESS_PROMPT.format(
                    content=task.content,
                    predecessor_tasks_info=predecessor_tasks_info,
                    subtasks_info=task.get_tasks_info('subtask'),
                    root_task=self.root_task.content,
                    files_info=self.file_manager.list_all_files(),
                    failure_record=f" The previous execution failed. Here's another chance.\n<failure_record>\n {error_message}\n</failure_record>\n" if error_message else ""
                )
        else:
            # root task prompt
            prompt = self.root_task_prompt.format(
                content=task.content,
                predecessor_tasks_info=predecessor_tasks_info,
                subtasks_info=task.get_tasks_info('subtask'),
                root_task=self.root_task.content,
                files_info=self.file_manager.list_all_files()
            )

        try:
            # build task agent
            model = ModelFactory.create(
                model_platform=ModelPlatformType.OPENAI,
                model_type=ModelType.GPT_4_1,
                model_config_dict={"temperature": 0},
            )
            agent_tools = []
            for selected_tool in task.agent['tools']:
                for available_tool in self.tools:
                    if(selected_tool == available_tool.openai_tool_schema['function']['name']):
                        agent_tools.append(available_tool)

            task_agent = ChatAgent(task.agent['system_message'], model=model, tools=agent_tools)
            agent_info = {"🧾 task": task.content, '💬 sys_msg': task.agent['system_message'], '⚒️ tools': task.agent['tools']}
            logger.info(f'Building Agent: \n{pformat(agent_info)}')

            response = await task_agent.astep(prompt, response_format=TaskResultWithFiles)
            result_dict = json.loads(response.msg.content)
            task_result = TaskResultWithFiles(**result_dict)
        except Exception as e:
            logger.error(
                f"Error occurred while processing task {task.id}:"
                f"\n{e}"
            )
            task.set_state(HTNTaskState.FAILED)
            updated_plan = update_plan(task.content, True)
            logger.info(f"📝Plan Updated\n\n{updated_plan}")

            return TaskResultWithFiles(content=f"Error occurred while processing task: {e}", failed=True, files=[])

        print(result_dict)
        task.result = task_result.content
        if task_result.files is None:
            task_result.files = []
        else:
            task_result.files = check_paths_of_result(task_result.files)

        if len(task_result.files):
            for f in task_result.files:
                assert type(f) == dict
                self.file_manager.add_file(**f)
        elif task.need_file_output and not task_result.failed:
            task_result.content = f"Error, the agent did not generate the required file. The result processed by the agent is: {task_result.content}"
            task_result.failed = True

        if(task_result.failed):
            task.set_state(HTNTaskState.FAILED)
            logger.info(f'❌Finished executing {task.id}: {task.name}')
        else:
            task.set_state(HTNTaskState.DONE)
            logger.info(f'✅Finished executing {task.id}: {task.name}')
        logger.info(f'📄Result: {task.result}')
        updated_plan = update_plan(task.content, task_result.failed)
        logger.info(f"📝Plan Updated\n\n{updated_plan}")
        return task_result

    async def execute_task_cl(self, task:HTNTask, error_message:str=None) -> TaskResultWithFiles:
        async with cl.Step(name=f"Executing {task.name}", type="execution", default_open=True, show_input=False) as step:
            step.input = task.name
            logger.info(f'🚀 Start executing{task.id}: {task.name}')
            task.set_state(HTNTaskState.RUNNING)
            task.cl_task.status = cl.TaskStatus.RUNNING
            await self.cl_task_list.send()
            predecessor_tasks_info = task.get_tasks_info('predecessor')

            if(task.parent):
                if(task.task_type == 'primitive'):
                    prompt = HTN_PRIMITIVE_TASK_PROCESS_PROMPT.format(
                        content=task.content,
                        predecessor_tasks_info=predecessor_tasks_info,
                        root_task=self.root_task.content,
                        files_info=self.file_manager.list_all_files(),
                        failure_record=f" The previous execution failed. Here's another chance.\n<failure_record>\n {error_message}\n</failure_record>\n" if error_message else ""
                    )
                elif(task.task_type == 'compound'):
                    prompt = HTN_COMPOUND_TASK_PROCESS_PROMPT.format(
                        content=task.content,
                        predecessor_tasks_info=predecessor_tasks_info,
                        subtasks_info=task.get_tasks_info('subtask'),
                        root_task=self.root_task.content,
                        files_info=self.file_manager.list_all_files(),
                        failure_record=f" The previous execution failed. Here's another chance.\n<failure_record>\n {error_message}\n</failure_record>\n" if error_message else ""
                    )
            else:
                # root task prompt
                prompt = self.root_task_prompt.format(
                    content=task.content,
                    predecessor_tasks_info=predecessor_tasks_info,
                    subtasks_info=task.get_tasks_info('subtask'),
                    root_task=self.root_task.content,
                    files_info=self.file_manager.list_all_files(),
                )
            try:
                # build task agent
                # agent={'system_message': task_content['system_message'], 'tools': task_content['tools']}
                model = ModelFactory.create(
                    model_platform=ModelPlatformType.OPENAI,
                    model_type=ModelType.GPT_4_1,
                    model_config_dict={"temperature": 0},
                )
                agent_tools = []
                for selected_tool in task.agent['tools']:
                    for available_tool in self.tools:
                        if(selected_tool == available_tool.openai_tool_schema['function']['name']):
                            agent_tools.append(available_tool)

                async with cl.Step(name=f"Building Agent", type="agent", default_open=True, show_input=False, language="json") as agent_step:
                    task_agent = ChatAgent(task.agent['system_message'], model=model, tools=agent_tools)
                    agent_info = {"🧾 task": task.content, '💬 sys_msg': task.agent['system_message'], '⚒️ tools': task.agent['tools']}
                    agent_step.output = json.dumps(agent_info, ensure_ascii=False, indent=4)
                    #print(json.dumps(agent_info, indent=4))
                    logger.info(f'Building Agent: \n{pformat(agent_info)}')

                response = await task_agent.astep(prompt, response_format=TaskResultWithFiles)
                result_dict = json.loads(response.msg.content)
                task_result = TaskResultWithFiles(**result_dict)
            except Exception as e:
                logger.error(
                    f"Error occurred while processing task {task.id}:"
                    f"\n{e}"
                )
                task.set_state(HTNTaskState.FAILED)
                task.cl_task.status = cl.TaskStatus.FAILED
                logger.info(f'❌Finished executing {task.id}: {task.name}')
                updated_plan = update_plan(task.content, True)
                logger.info(f"📝Plan Updated\n\n{updated_plan}")
                name = '📝 Plan Updated: todo.md'
                element = cl.Text(name=name, content=change_to_frontenf_md(updated_plan), display="side")
                await cl.Message(
                    content=name,
                    elements=[element]
                ).send()
                if(task.parent):
                    async for text in yield_text(f"Error occurred while processing task: {e}", speed=1e-2):
                        await step.stream_token(text)
                else:
                    step.output = ''
                await self.cl_task_list.send()
                return TaskResultWithFiles(content=f"Error occurred while processing task: {e}", failed=True, files=[])

            task.result = task_result.content
            if task_result.files is None:
                task_result.files = []
            else:
                task_result.files = check_paths_of_result(task_result.files)
            if len(task_result.files):
                for f in task_result.files:
                    assert type(f) == dict
                    self.file_manager.add_file(**f)
            elif task.need_file_output and not task_result.failed:
                task_result.content = f"Error, the agent did not generate the required file. The result processed by the agent is: {task_result.content}"
                task_result.failed = True

            if(task_result.failed):
                task.set_state(HTNTaskState.FAILED)
                task.cl_task.status = cl.TaskStatus.FAILED
                logger.info(f'❌Finished executing {task.id}: {task.name}')
            else:
                task.set_state(HTNTaskState.DONE)
                task.cl_task.status = cl.TaskStatus.DONE
                logger.info(f'✅Finished executing {task.id}: {task.name}')

            logger.info(f'📄Result: {task.result}')
            updated_plan = update_plan(task.content, task_result.failed)
            logger.info(f"📝Plan Updated\n\n{updated_plan}")

            name = '📝 Plan Updated: todo.md'
            element = cl.Text(name=name, content=change_to_frontenf_md(updated_plan), display="side")
            await cl.Message(
                content=name,
                elements=[element]
            ).send()

            if(task.parent):
                #step.stream_token(task_result)

                async for text in yield_text(task_result.content, speed=1e-2):
                    await step.stream_token(text)

            else:
                step.output = ''

            #step.output = task_result.content


            await self.cl_task_list.send()

        return task_result

if __name__ == "__main__":
    import asyncio
    from dotenv import load_dotenv
    load_dotenv()
    from toolkits import DomainToolkit
    from camel.toolkits import CodeExecutionToolkit, BrowserToolkit

    print(os.environ.get('START_CHAINLIT', 0))

    models = {
        "planning": ModelFactory.create(
            model_platform=ModelPlatformType.OPENAI,
            model_type=ModelType.GPT_5,
            model_config_dict={"temperature": 0},
        ),
    }
    tools = [
        *BrowserToolkit(
            headless=False,
        ).get_tools(),
        *CodeExecutionToolkit(sandbox="subprocess", verbose=True).get_tools(),
        *DomainToolkit(cache_dir='tmp/file/').get_tools(),
    ]

    htn = HTN(
        task="Compile a report on GPT 4.1",
        planning_model=models['planning'],
        tools=tools)
    asyncio.run(htn.build_htn())
    asyncio.run(htn.htn_planning(htn.root_task))
