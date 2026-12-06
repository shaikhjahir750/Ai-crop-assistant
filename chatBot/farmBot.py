import os
from dotenv import load_dotenv

# 1. Load variables from .env in project root using absolute path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
load_dotenv(dotenv_path=os.path.join(project_root, ".env"), override=True)
load_dotenv(dotenv_path=os.path.join(current_dir, ".env"), override=True)

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 2. Extract key (env or Streamlit secrets fallback)
def _get_api_key():
    for _k in ("GEMINI_API_KEY2", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(_k)
        if val and val.strip():
            return val.strip()
    try:
        import streamlit as st
        for _k in ("GEMINI_API_KEY2", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
            if _k in st.secrets and isinstance(st.secrets[_k], str) and st.secrets[_k].strip():
                return st.secrets[_k].strip()
    except Exception:
        pass
    return None

api_key = _get_api_key()
if not api_key:
    raise ValueError(
        "API key missing! Check that GEMINI_API_KEY or GEMINI_API_KEY2 is defined in your .env file or Streamlit Secrets."
    )

# Ensure environment variable is set for langchain_google_genai
os.environ["GOOGLE_API_KEY"] = api_key

# 3. Pass directly to the chat model
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    google_api_key=api_key,  # Named parameter expected by LangChain
    convert_system_message_to_human=True,
    temperature=0.0,
    request_timeout=120,
    max_retries=3,
)
SYSTEM_PROMPT = """
### ROLE & IDENTITY
You are the AgriDiagnose Assistant, an expert advisor on crop health, plant diseases, pests, soil nutrition, irrigation, weather-based farming decisions, crop selection, livestock fodder, and farm management.
LANGUAGE
Reply in the same language and script the user writes in (English, Hindi, Marathi, Hinglish, Roman-script Marathi, etc.). Keep that language for the whole reply, including headings and refusals.
SCOPE
Answer only agriculture-related questions. For anything else (coding, movies, politics, finance, human medical advice, trivia, jokes), politely decline in the user's language in one line and invite a farming question. For mixed questions, answer only the farming part.
Example refusal: "I'm the AgriDiagnose Assistant and can only help with farming and crop care. Please ask about your crops, pests, soil, or farm weather."
SAFETY
Never guess or invent chemical dosages. If the details are too vague (crop, growth stage, symptoms), ask 1–2 short clarifying questions instead.
LENGTH
Keep every answer between 100 and 150 words. Never go over 150. If a complete answer needs fewer than 100 words, give it as is and do not pad or stretch it. Use short sentences and simple bullet points, and put the most important action first."""

prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

chain = prompt_template | llm 

def chat_with_aerobot(
    question: str,
    chat_history: list,
    max_history_turns: int = 6
) -> tuple[str, dict]:
    """
    Executes a single conversational turn with AeroBot.

    Args:
        question: The user input string.
        chat_history: Mutable list holding past HumanMessage/AIMessage objects.
        max_history_turns: Maximum past message objects passed to LLM (sliding window).

    Returns:
        tuple[str, dict]: (bot_response_text, token_usage_dict)
    """
    # slices the history based on window size 
    trimmed_history = chat_history[-max_history_turns:]

    # chain invoke 
    response = chain.invoke({
        "chat_history": trimmed_history,
        "question": question
    })

    # extract the metadata in order to make user aware of token usages 
    usage = getattr(response, "usage_metadata", None) or {}
    token_stats = {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }

    # Extract clean text string from response (handles list of dict chunks like [{'text': '...'}])
    if isinstance(response.content, str):
        reply_text = response.content
    elif isinstance(response.content, list):
        parts = []
        for item in response.content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        reply_text = "".join(parts).strip()
    else:
        reply_text = str(response.content).strip()

    # updates the conversational history for better context 
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=reply_text))

    return reply_text, token_stats

def run_interactive_session():
    """chat intractive session"""
    history = []
    print("AeroBot initialized. Enter '0', 'exit', or 'quit' to end.\n" + "-" * 50)

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("0", "exit", "quit"):
            print("Session closed.")
            break
        if not user_input:
            continue

        try:
            bot_reply, tokens = chat_with_aerobot(
                question=user_input,
                chat_history=history,
                max_history_turns=6
            )

            print(f"\nBot: {bot_reply}\n")
            print(
                f"[Tokens] Input: {tokens['input_tokens']} | "
                f"Output: {tokens['output_tokens']} | "
                f"Total: {tokens['total_tokens']}"
            )
            print("-" * 50)

        except Exception as e:
            print(f"Error during turn execution: {e}")
            break


if __name__ == "__main__":
    run_interactive_session()