from datetime import datetime


def save_chat(user_input, response):

    current_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with open(
        "chat_logs/logs.txt",
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            f"\n[{current_time}]"
        )

        file.write(
            f"\nUser: {user_input}"
        )

        file.write(
            f"\nBot: {response}\n"
        )