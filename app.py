import chainlit as cl
import asyncio
import os
from htn.htn_planner import HTN
from htn.file_manager import FileManager
from run import build_htn_args
from toolkits import yield_word
from dotenv import load_dotenv

load_dotenv()

@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Material Q&A",
            message="Summarize the latest application of alloy materials in the catalytic field",
            icon="/public/icon/search.png",
        ),

        cl.Starter(
            label="Material Calculation",
            message="Calculate the energy of Ni(HO)2, and return its structure file",
            icon="/public/icon/calculation.png",
        ),
        cl.Starter(
            label="Material Design",
            message="Design highly active high entropy alloy (HEA) catalysts for hydrogen evolution reaction (HER) in an alkaline environment based on the literature file",
            icon="/public/icon/catalyst.png",
        ),
    ]

def extract_files_from_text(text:str):
    import re
    import os
    pattern = r"`\s*(.*?)\s*`"
    matches = re.findall(pattern, text)
    elements = []
    files = []
    for match in list(set(matches)):
        if(os.path.exists(match)):
            file = cl.File(name=match,path=match,display="inline")
            files.append(match)
            elements.append(file)

    if(elements):
        msg = cl.Message(content="File List\n", elements=elements)
        return msg
    else:
        return None

async def run_htn(htn: HTN):
    building_task = asyncio.create_task(htn.build_htn())
    cl.user_session.set("building_task", building_task)
    await building_task

    response = None
    for _ in range(3):
        planning_task = asyncio.create_task(htn.htn_planning(htn.root_task))
        cl.user_session.set("planning_task", planning_task)
        response = await planning_task
        if response != "Replanning":
            return response
    return response

@cl.on_message
async def main(message: cl.Message):

    import os
    os.environ['START_CHAINLIT'] = '1'
    content = message.content.strip()
    file_manager = FileManager()
    args = build_htn_args()

    if(len(message.elements) and isinstance(message.elements[0], cl.element.File)):
        for element in message.elements:
            if isinstance(element, cl.element.File):
                file_manager.add_file(os.path.basename(element.name or element.path), 'uploaded file by the user', element.path)
                content += f'\n I have uploaded a file: `{element.path}`'
    elif message.content == "Design highly active high entropy alloy (HEA) catalysts for hydrogen evolution reaction (HER) in an alkaline environment based on the literature file":
        files = None
        while files is None:
            files = await cl.AskFileMessage(
                content="upload a literature file (.csv) to continue",
                accept=[".csv"],
                max_size_mb=10
            ).send()

        # get the first file user uploaded
        content = content + f'\n I have uploaded a file: `{files[0].path}`'
        file_manager.add_file(files[0].name, 'uploaded file by the user', files[0].path)

    htn = HTN(
        task=content,
        planning_model=args['models']['planning_model'],
        tools=args['tools'],
        file_manager=file_manager,
    )
    cl.user_session.set("htn", htn)
    try:
        response = await run_htn(htn)
    except asyncio.CancelledError:
        raise
    except Exception:
        htn.cl_task_list.status = "Failed"
        await htn.cl_task_list.send()
        raise
    htn.cl_task_list.status = "Failed" if response in ("Replanning", "Fatal error!") else "Done"
    await htn.cl_task_list.send()

    msg = cl.Message(content="")
    async for text in yield_word(response, 0.05):
        await msg.stream_token(text)

    files = [cl.File(name=item.filename, path=item.file_path, display="inline")
             for item in file_manager.list_all_files() if os.path.isfile(item.file_path)]
    if files:
        await cl.Message(content="File List", elements=files).send()
    else:
        msg = extract_files_from_text(response)
        if msg:
            await msg.send()
    print(response)
    return response

@cl.on_stop
async def on_stop():
    tasks = [cl.user_session.get(key) for key in ("building_task", "planning_task")]
    for task in tasks:
        if task is not None and not task.done():
            task.cancel()
    await asyncio.gather(*(task for task in tasks if task is not None), return_exceptions=True)
    htn = cl.user_session.get("htn")
    if htn is not None:
        htn.cl_task_list.status = "Cancelled"
        await htn.cl_task_list.send()
