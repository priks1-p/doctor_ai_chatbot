import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# Set page config for a premium and wide experience
st.set_page_config(
    page_title="MediBot - AI Medical Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium custom CSS styling (Only styling the header and demo banner to avoid theme clashes)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

    /* Header styling */
    .header-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 50%, #3B82F6 100%);
        padding: 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(59, 130, 246, 0.15);
        color: white !important;
        text-align: center;
    }
    
    .header-title {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 2.5rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.5rem 0 !important;
        color: white !important;
    }

    .header-subtitle {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 1.1rem !important;
        font-weight: 400 !important;
        color: rgba(255, 255, 255, 0.9) !important;
        margin: 0 !important;
    }

    /* Demo Banner */
    .demo-banner {
        background-color: rgba(59, 130, 246, 0.1) !important;
        border: 1px solid rgba(59, 130, 246, 0.3) !important;
        padding: 1rem 1.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 12px;
    }
</style>
""", unsafe_allow_html=True)

DB_FAISS_PATH = "vectorstore/db_faiss"

@st.cache_resource
def get_vectorstore():
    try:
        embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
        db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
        return db
    except Exception as e:
        st.error(f"Error loading FAISS vector store: {e}")
        return None

def set_custom_prompt(custom_prompt_template):
    return PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])

def generate_offline_answer(query, docs):
    if not docs:
        return "I could not find any relevant matches in the medical database."
    
    intro = f"### 📑 Local Encyclopedia Matches\n\n*Below are the exact relevant entries retrieved from the **Gale Encyclopedia of Medicine (2nd Edition)***:\n\n"
    
    paragraphs = []
    for idx, doc in enumerate(docs):
        text = doc.page_content.strip()
        page = doc.metadata.get('page', 'N/A')
        # Clean linebreaks
        cleaned_text = " ".join(text.split())
        
        # Limit preview length
        preview = cleaned_text[:500]
        if len(cleaned_text) > 500:
            preview += "..."
            
        paragraphs.append(f"**Source {idx+1} (Page {page}):**\n\n{preview}\n")
        
    synthesized = "\n\n".join(paragraphs)
    footer = "\n\n---\n*💡 **Offline Demo Mode**: To enable conversational answers, select **Groq API (Live)** in the sidebar and enter your Groq API key.*"
    return intro + synthesized + footer

def main():
    # Premium Header
    st.markdown("""
        <div class="header-card">
            <h1 class="header-title">🩺 MediBot</h1>
            <p class="header-subtitle">Your Intelligent AI Medical Companion powered by the Gale Encyclopedia of Medicine</p>
        </div>
    """, unsafe_allow_html=True)

    # Sidebar setup
    st.sidebar.markdown("## ⚙️ Configuration")
    
    connection_mode = st.sidebar.radio(
        "Choose Mode:",
        options=["Demo (Offline / Free)", "Groq API (Live)"],
        index=0,
        help="Demo mode searches local Gale Encyclopedia files without requiring API keys. Live mode uses Groq LLMs."
    )

    # Check for GROQ_API_KEY in environment
    env_key = os.environ.get("GROQ_API_KEY", "")
    groq_api_key = ""
    
    if connection_mode == "Groq API (Live)":
        if env_key:
            st.sidebar.success("✅ Groq API Key found in Environment")
            groq_api_key = env_key
        else:
            st.sidebar.warning("⚠️ Groq API Key not found in Env")
            groq_api_key = st.sidebar.text_input(
                "Enter Groq API Key:",
                type="password",
                placeholder="gsk_...",
                help="Get your free key from console.groq.com"
            )

        # Model Selection
        model_choice = st.sidebar.selectbox(
            "Select LLM Model:",
            options=[
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
                "mixtral-8x7b-32768"
            ],
            index=0,
            help="llama-3.3-70b-versatile is highly recommended for medical reasoning."
        )
    else:
        st.sidebar.info("💡 Running in Free Demo Mode. No keys needed!")

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
        ### 📖 Knowledge Source
        This chatbot operates using **RAG** (Retrieval-Augmented Generation) on the **Gale Encyclopedia of Medicine**. 
        
        It retrieves verified clinical reference documents to answer your questions.
    """)

    # Check if vectorstore exists
    vectorstore = get_vectorstore()
    if not vectorstore:
        st.error("Error: The medical vector database (vectorstore/db_faiss) could not be loaded.")
        return

    # Banner message depending on the mode
    if connection_mode == "Demo (Offline / Free)":
        st.markdown("""
            <div class="demo-banner">
                <div>
                    <b>Offline Demo Mode Active</b> — Enter any query below to retrieve verified matches directly from the Gale Encyclopedia. No API keys needed!
                </div>
            </div>
        """, unsafe_allow_html=True)
    elif not groq_api_key:
        st.markdown("""
            <div style="background-color: rgba(239, 68, 68, 0.08); border: 1px solid rgba(239, 68, 68, 0.2); padding: 1.5rem; border-radius: 16px; margin-bottom: 1.5rem;">
                <h3 style="color: #ef4444; margin-top:0;">🔑 Groq API Key Required for Live AI Mode</h3>
                <p>To run in Live AI mode, you need a free Groq API key.</p>
                <ol>
                    <li>Go to <a href="https://console.groq.com/" target="_blank" style="font-weight: 600;">console.groq.com</a> to sign up.</li>
                    <li>Create an API Key and enter it in the sidebar.</li>
                    <li>Or, switch to <b>Demo (Offline / Free)</b> mode in the sidebar to try it instantly!</li>
                </ol>
            </div>
        """, unsafe_allow_html=True)
        return

    # Chat interface session state initialization
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Display past messages
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.markdown(message['content'])

    # Handle new user input
    prompt = st.chat_input("Ask me any medical question...")

    if prompt:
        # Display user message
        with st.chat_message('user'):
            st.markdown(prompt)
        st.session_state.messages.append({'role': 'user', 'content': prompt})

        with st.spinner("🔍 Reviewing medical encyclopedia..."):
            try:
                # Common Vector store retrieval step
                retriever = vectorstore.as_retriever(search_kwargs={'k': 3})
                retrieved_docs = retriever.invoke(prompt)

                if connection_mode == "Demo (Offline / Free)":
                    result = generate_offline_answer(prompt, retrieved_docs)
                else:
                    # Live LLM Generation using Groq
                    CUSTOM_PROMPT_TEMPLATE = """
                    Use the pieces of information provided in the context to answer user's question.
                    If you dont know the answer, just say that you dont know, dont try to make up an answer. 
                    Dont provide anything out of the given context

                    Context: {context}
                    Question: {question}

                    Start the answer directly. No small talk please.
                    """
                    
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=ChatGroq(
                            model_name=model_choice,
                            temperature=0.1,
                            groq_api_key=groq_api_key,
                        ),
                        chain_type="stuff",
                        retriever=retriever,
                        return_source_documents=True,
                        chain_type_kwargs={'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
                    )
                    response = qa_chain.invoke({'query': prompt})
                    result = response["result"]

                # Display assistant response
                with st.chat_message('assistant'):
                    st.markdown(result)

                # Store response in session state
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': result
                })

            except Exception as e:
                st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()