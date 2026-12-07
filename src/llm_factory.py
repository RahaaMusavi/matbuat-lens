import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

def get_structured_llm(schema, env_var: str = "TEXT_MODEL", default: str = "ollama:qwen2.5:7b"):
    model_spec = os.getenv(env_var, default)
    llm = init_chat_model(model_spec, temperature=0.0)
    return llm.with_structured_output(schema)