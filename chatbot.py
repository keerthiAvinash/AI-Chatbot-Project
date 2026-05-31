from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from colorama import Fore, init

import torch
import warnings

from utils.config import *
from utils.memory import trim_history
from utils.logger import save_chat

warnings.filterwarnings("ignore")

init(autoreset=True)

print("Loading AI model...\n")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

tokenizer.pad_token = tokenizer.unk_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="cpu",
    torch_dtype=torch.float32
)

messages = [
    {
        "role": "system",
        "content":
        "You are a helpful AI assistant. Give short and concise answers."
    }
]

print(
    Fore.GREEN +
    "Chatbot Started!"
)

print(
    Fore.YELLOW +
    "Type /help for commands.\n"
)

while True:

    user_input = input("> ")

    if user_input.lower() == "/exit":
        break

    if user_input.lower() == "/help":

        print(
            """
Available Commands

/help
/clear
/history
/exit
            """
        )

        continue

    if user_input.lower() == "/clear":

        messages = [messages[0]]

        print(
            Fore.CYAN +
            "Conversation Cleared."
        )

        continue

    messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    messages = trim_history(
        messages,
        MAX_HISTORY
    )

    tokenized = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        max_length=512
    )

    with torch.inference_mode():

        outputs = model.generate(
            tokenized["input_ids"],
            attention_mask=tokenized[
                "attention_mask"
            ],
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            do_sample=True,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
            pad_token_id=
            tokenizer.pad_token_id
        )

    response = tokenizer.decode(
        outputs[0][
            tokenized[
                "input_ids"
            ].shape[-1]:
        ],
        skip_special_tokens=True
    )

    print(
        Fore.GREEN +
        f"\nBot: {response}\n"
    )

    save_chat(
        user_input,
        response
    )

    messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )