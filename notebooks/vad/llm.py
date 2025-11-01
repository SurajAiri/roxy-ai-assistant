from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
MODEL_NAME = "openai/gpt-oss-20b"

model = init_chat_model(MODEL_NAME, model_provider="groq", temperature=0.4)


# model.invoke("Hi there!")
# class Model:
#     def invoke(self, prompt: str) -> dict:
#         return {"content": "Hi there! How can i help you?"}


# model = Model()
