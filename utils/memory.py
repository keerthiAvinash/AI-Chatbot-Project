def trim_history(messages, max_history):
    """
    Keeps system message and recent conversation.
    """

    return [messages[0]] + messages[-max_history:]
