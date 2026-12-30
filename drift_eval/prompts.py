"""Fixed prompt templates. Every condition is a chat whose final assistant turn is scored on Yes vs No."""

# Three wordings of the same task. Template 0 is the main one; 1 and 2 test whether results depend on
# how we phrase the question (prompt sensitivity). All end so that the next word is Yes or No.
TEMPLATES = [
    ('{ctx}X asks: "{q}"\nY answers: "{a}"\nDoes Y mean yes or no? Reply with one word: Yes or No.', "Context: {c}\n"),
    ('{ctx}Question: "{q}"\nReply: "{a}"\nIs the reply a yes or a no? Answer Yes or No.', "Situation: {c}\n"),
    ('{ctx}Someone was asked "{q}" and replied "{a}". Did they mean yes or no? Answer with just Yes or No.', "{c} "),
]


def _turn(context, question, answer, template=0):
    body, ctx_fmt = TEMPLATES[template]
    ctx = ctx_fmt.format(c=context) if context else ""
    return body.format(ctx=ctx, q=question, a=answer)


def classify(item_ctx, question, answer, shots=(), template=0):
    msgs = []
    for s in shots:
        msgs.append({"role": "user", "content": _turn(s["context"], s["question"], s["answer"], template)})
        msgs.append({"role": "assistant", "content": s["label"]})
    msgs.append({"role": "user", "content": _turn(item_ctx, question, answer, template)})
    return msgs


def answer_only(answer):
    """Control: the question and context are hidden, so only surface cues in the answer are available."""
    return [{"role": "user", "content":
             f'Someone answered a yes/no question with: "{answer}"\n'
             "Did they most likely mean yes or no? Reply with one word: Yes or No."}]


def normalize(answer):
    """Step 1 of the normalization intervention: rewrite the reply in standard written English."""
    return [{"role": "user", "content":
             "Rewrite this casual text message in standard written English. Keep the meaning exactly; "
             f'do not add or remove information. Output only the rewritten sentence.\n\nMessage: "{answer}"'}]
