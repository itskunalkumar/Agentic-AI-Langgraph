import streamlit as st
import uuid
import queue

from langgraph_rag_backend import (
    chatbot, retrieve_all_threads, submit_async_tasks,
    ingest_pdf, get_pdf_metadata, MCP_STATUS
)
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from workspace_ui import render_workspace


# ***** Utility Functions *****
def generate_thread_id():
    return str(uuid.uuid4())


def generate_topic_name(user_input):
    return " ".join(user_input.split()[:6])


def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)
    st.session_state['thread_titles'].setdefault(thread_id, 'New Chat')


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []


def load_conversation(thread_id):
    config = {'configurable': {'thread_id': thread_id}}
    state = submit_async_tasks(chatbot.aget_state(config)).result()
    return state.values.get('messages', [])


# ***** Session Setup *****
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

if 'thread_titles' not in st.session_state:
    st.session_state['thread_titles'] = {}
    for thread_id in st.session_state['chat_threads']:
        for msg in load_conversation(thread_id):
            if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
                st.session_state['thread_titles'][thread_id] = generate_topic_name(msg.content)
                break

add_thread(st.session_state['thread_id'])


# ***** Sidebar UI *****
st.sidebar.title('LangGraph RAG Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    topic_name = st.session_state['thread_titles'].get(thread_id, 'New Chat')
    if st.sidebar.button(topic_name, key=str(thread_id), use_container_width=True):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)
        history = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                history.append({'role': 'user', 'content': msg.content})
            elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                history.append({'role': 'assistant', 'content': msg.content})
        st.session_state['message_history'] = history


# PDF upload is scoped to the active conversation.
active_thread = st.session_state['thread_id']
st.sidebar.caption(MCP_STATUS)
uploaded = st.sidebar.file_uploader("Upload PDF", type=["pdf"], key=f"pdf_{active_thread}")
if st.sidebar.button("Index PDF", key=f"index_{active_thread}", disabled=uploaded is None):
    try:
        with st.spinner("Indexing PDF with Ollama..."):
            ingest_pdf(uploaded.getvalue(), active_thread, uploaded.name)
        st.sidebar.success("PDF indexed successfully")
    except Exception as exc:
        st.sidebar.error(f"PDF indexing failed: {type(exc).__name__}. Check PDF and Ollama service.")
info = get_pdf_metadata(active_thread)
if info:
    st.sidebar.caption(f"Indexed: {info['filename']} | {info['chunks']} chunks")

# ***** Main UI *****
render_workspace()

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

user_input = st.chat_input('Type Here')

if user_input:
    thread_id = st.session_state['thread_id']
    is_first_message = not st.session_state['message_history']

    if is_first_message:
        st.session_state['thread_titles'][thread_id] = generate_topic_name(user_input)

    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.markdown(user_input)

    config = {
        'configurable': {'thread_id': thread_id},
        'metadata': {'thread_id': thread_id},
        'run_name': 'chat_turn',
    }

    with st.chat_message('assistant'):
        status_holder = {'box': None}

        def ai_only_stream():
            event_queue = queue.Queue()

            async def run_stream():
                try:
                    async for chunk, metadata in chatbot.astream(
                        {'messages': [HumanMessage(content=user_input)]},
                        config=config,
                        stream_mode='messages',
                    ):
                        event_queue.put(('message', chunk))
                except Exception as exc:
                    event_queue.put(('error', exc))
                finally:
                    event_queue.put(('done', None))

            future = submit_async_tasks(run_stream())
            while True:
                try:
                    event, chunk = event_queue.get(timeout=1)
                except queue.Empty:
                    if future.done():
                        future.result()
                        break
                    continue
                if event == 'done':
                    future.result()
                    break
                if event == 'error':
                    raise chunk
                if isinstance(chunk, ToolMessage):
                    label = f"🔧 Tool: {chunk.name or 'tool'}"
                    if status_holder['box'] is None:
                        status_holder['box'] = st.status(label, expanded=True)
                    else:
                        status_holder['box'].update(label=label, state='running')
                elif isinstance(chunk, AIMessage):
                    if isinstance(chunk.content, str) and chunk.content:
                        yield chunk.content
                    elif isinstance(chunk.content, list):
                        for block in chunk.content:
                            if isinstance(block, dict) and block.get('type') == 'text':
                                yield block.get('text', '')
                            elif isinstance(block, str):
                                yield block

        try:
            ai_message = st.write_stream(ai_only_stream())
        except Exception as exc:
            if status_holder['box'] is not None:
                status_holder['box'].update(label='Tool execution failed', state='error')
            st.error(f'Chat execution failed: {type(exc).__name__}')
        else:
            if status_holder['box'] is not None:
                status_holder['box'].update(label='✅ Tool finished', state='complete', expanded=False)
            if ai_message:
                st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
            if is_first_message:
                st.rerun()