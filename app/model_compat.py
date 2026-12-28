"""One place that decides which OpenAI model we call, and sends the parameters it accepts.

Why this exists: OpenAI removes gpt-4o and gpt-4o-mini from the API on 14 Jan 2027 and names
gpt-6-luna the replacement for both. luna belongs to a newer family that rejects two parameters
every script here used to pass:

  * `max_tokens`  -- it wants `max_completion_tokens` instead (hard 400).
  * `temperature` -- it accepts only the default (hard 400 on temperature=0). Determinism comes
                     from `reasoning_effort="none"`, which also stops reasoning tokens eating the
                     completion budget; without it a small budget returns an empty answer.

All three verified against the live API on 4 Nov 2026.

Set FPL_GPT_MODEL to change the model everywhere, including back to gpt-4o while it lasts.
"""
import os

# DEFAULT IS STILL gpt-4o, deliberately. The migration mechanism below is finished and tested,
# but a back-to-back run of the real sponsor prompt on 6 stored pages (4 Nov 2026) showed luna is
# NOT equivalent for ROSTER EXTRACTION, and no single reasoning setting fixes it:
#   masstimber  reasoning off -> 0 sponsors, default reasoning -> the right 50
#   IIoT World  reasoning off -> the right 66, default reasoning -> 1 (it drops the "Past
#               Sponsors" block that partners.past_edition exists to exclude DOWNSTREAM, by label)
#   devoxx      luna BETTER (23 vs 15, and "Red Hat" where gpt-4o read "RH")
#   2 pages identical, 1 page both failed
# So flipping extraction today would lose real records. Set FPL_GPT_MODEL=gpt-6-luna to
# switch everything over once extraction has been evaluated properly on a bigger sample.
# gpt-4o is removed from the API on 14 Jan 2027, so this has to be settled before then.
MODEL = os.environ.get("FPL_GPT_MODEL", "gpt-4o")

# $ per 1M tokens (input, output), read off the published price list on 4 Nov 2026.
PRICES = {"gpt-6-luna": (0.10, 0.50), "gpt-6-sol": (2.00, 10.00), "gpt-5.6-luna": (0.20, 1.00),
          "gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60)}


def _newer(model) -> bool:
    """True for the gpt-5.x / gpt-6.x families, which take the new parameter names."""
    return str(model).startswith(("gpt-5", "gpt-6"))


def shape(kw: dict) -> dict:
    """`kw` rewritten to the parameters its model actually accepts. Older models pass through
    untouched, so this is inert while FPL_GPT_MODEL names a gpt-4o model."""
    kw = dict(kw)
    kw.setdefault("model", MODEL)
    if not _newer(kw["model"]):
        return kw
    if "max_tokens" in kw:
        kw["max_completion_tokens"] = kw.pop("max_tokens")
    kw.pop("temperature", None)
    kw.setdefault("reasoning_effort", "none")
    return kw


def create(client, **kw):
    """chat.completions.create with the parameters this model accepts."""
    return client.chat.completions.create(**shape(kw))
