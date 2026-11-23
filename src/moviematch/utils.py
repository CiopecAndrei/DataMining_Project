import re


def display_title(title: str) -> str:
    match = re.match(
        r"^(.*), (The|A|An) \((\d{4})\)$",
        title,
    )

    if match:
        name, article, year = match.groups()
        return f"{article} {name} ({year})"

    return title
