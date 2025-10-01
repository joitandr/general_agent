from enum import Enum

class ModelProvider(Enum):
    OPENAI = 'openai'
    GEMINI = 'gemini'
    MISTRAL = 'mistral'
    TOGETHERAI = 'togetherai'
    GROQ = 'groq'
    