import streamlit as st
from langgraph_tool_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from workspace_ui import render_workspace
from pathlib import Path
import uuid

# ***** Utility Functions *****
def genearte_thread_id():
    thread_id = str(uuid.uuid4())
    return thread_id

def generate_topic_name(user_input):
    words = user_input.split()
    return " ".join(words[:6])
    
def reset_chat():
    thread_id =  genearte_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)
        
    if thread_id not in st.session_state['thread_titles']:
        st.session_state['thread_titles'][thread_id] = "New Chat"
        
def load_conversation(thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    return chatbot.get_state(config = config).values.get('messages',[])
 

# ***** Session Setup *****

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []
    
if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = genearte_thread_id()
    
if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()
    
if 'thread_titles' not in st.session_state:
    st.session_state['thread_titles'] = {}

    for thread_id in st.session_state['chat_threads']:
        messages = load_conversation(thread_id)

        for msg in messages:
            if isinstance(msg, HumanMessage):
                st.session_state['thread_titles'][thread_id] = (
                    generate_topic_name(msg.content)
                )
                break
    
add_thread(st.session_state['thread_id'])
    
    
# ***** Sidebar UI *****


st.sidebar.title('Langgraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    topic_name = st.session_state['thread_titles'].get(thread_id, "New Chat")
    if st.sidebar.button(topic_name,key=str(thread_id),use_container_width=True ):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        
        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'
            temp_messages.append({'role':role, 'content':msg.content})
            
        st.session_state['message_history'] = temp_messages 
      

# ***** Main UI *****
render_workspace()

#config = {"configurable": {"thread_id": st.session_state['thread_id']}}
config = {
    "configurable": {"thread_id": st.session_state["thread_id"]},
    "metadata": {
        "thread_id": st.session_state["thread_id"]
    },
    "run_name": "chat_turn",
}

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input  = st.chat_input('Type Here')

if user_input:
    thread_id = st.session_state['thread_id']

    # Generate topic from the first user message
    is_first_message = not st.session_state['message_history']

    if is_first_message:
        st.session_state['thread_titles'][thread_id] = (generate_topic_name(user_input))

    st.session_state['message_history'].append({ 'role': 'user','content': user_input})

    with st.chat_message('user'):
        st.markdown(user_input)

    with st.chat_message("assistant"):
            # Use a mutable holder so the generator can set/modify it
            status_holder = {"box": None}

            def ai_only_stream():
                for message_chunk, metadata in chatbot.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                    stream_mode="messages",
                ):
                    # Lazily create & update the SAME status container when any tool runs
                    if isinstance(message_chunk, ToolMessage):
                        tool_name = getattr(message_chunk, "name", "tool")
                        if status_holder["box"] is None:
                            status_holder["box"] = st.status(
                                f"🔧 Using `{tool_name}` …", expanded=True
                            )
                        else:
                            status_holder["box"].update(
                                label=f"🔧 Using `{tool_name}` …",
                                state="running",
                                expanded=True,
                            )

                    # Stream ONLY assistant tokens
                    if isinstance(message_chunk, AIMessage):
                        yield message_chunk.content

            ai_message = st.write_stream(ai_only_stream())

            # Finalize only if a tool was actually used
            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="✅ Tool finished", state="complete", expanded=False
                )

    st.session_state['message_history'].append({'role': 'assistant','content': ai_message})

    # Refresh sidebar after generating topic
    if is_first_message:
        st.rerun()