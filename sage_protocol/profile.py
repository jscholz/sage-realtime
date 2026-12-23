"""Session identity supplied by the caller."""
import unicodedata
from dataclasses import dataclass, field


MAX_NAME = 64
MAX_ALIASES = 8
MAX_TEXT = 1000
DEFAULT_USER_NAME = "the owner"


def clean(text):
    return " ".join("".join(c for c in text if c.isspace() or unicodedata.category(c) not in ("Cc", "Cf")).split())


@dataclass(frozen=True)
class Profile:
    agent: dict
    user: dict = field(default_factory=dict)
    abilities: str = ""
    about: str = ""
    tell_model: str = "none"
    context: str = "call"
    notes: str = ""
    attention_s: float = 20.0

    def __post_init__(self):
        if (not isinstance(self.agent, dict) or self.agent.keys() - {"name", "aliases"}
                or not isinstance(self.user, dict) or self.user.keys() - {"name", "role"}
                or type(self.attention_s) not in (int, float) or not 0 <= self.attention_s < float("inf")
                or self.context not in ("call", "meeting") or not isinstance(self.notes, str)
                or self.tell_model not in ("none", "seed")):
            raise ValueError("Invalid profile")
        name = self.agent.get("name")
        aliases = self.agent.get("aliases", [])
        if (not isinstance(aliases, list) or len(aliases) > MAX_ALIASES
                or not all(isinstance(s, str) and len(s) <= MAX_NAME for s in (name, *aliases, *self.user.values()))
                or not all(isinstance(s, str) and len(s) <= MAX_TEXT for s in (self.abilities, self.about, self.notes))
                or not clean(name)):
            raise ValueError("Invalid profile fields or length")
        agent = dict(name=clean(name))
        if "aliases" in self.agent:
            agent["aliases"] = [clean(alias) for alias in aliases]
        object.__setattr__(self, "agent", agent)
        object.__setattr__(self, "user", {k: clean(v) for k, v in self.user.items()})

    @property
    def user_name(self) -> str:
        return self.user.get("name", "").strip() or DEFAULT_USER_NAME

    @property
    def names(self):
        return tuple(n.strip() for n in [self.agent["name"], *self.agent.get("aliases", [])] if n.strip())

    def describe(self):
        name, *aliases = self.names
        if aliases:
            name += " (also called " + ", ".join(aliases) + ")"
        lines = [f"The assistant is called {name}."]
        role = self.user.get("role", "").strip()
        user = f"{self.user_name}, {role}" if role else self.user_name
        lines.append(f"The user is {user}.")
        if self.context == "meeting":
            lines.append("This is a meeting. Other people are present and the user may not be addressing the assistant.")
        else:
            lines.append("This is a call.")
        if self.abilities:
            lines.append("The agent behind the assistant can " + self.abilities.rstrip(". ") + ".")
        if self.about:
            lines.append(self.about)
        if self.notes:
            lines.append(self.notes)
        return "\n".join(lines)

    def seed_text(self):
        return " ".join(self.describe().split())[:MAX_TEXT]
