import json
import os
from datetime import datetime, timezone, timedelta
from typing import Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST)
today_str = now_ist.strftime("%B %d, %Y")
timestamp_ist = now_ist.strftime("%Y-%m-%d %I:%M %p IST")
edition_str = now_ist.strftime("%b %d, %Y EDITION").upper()


class TechItem(BaseModel):
    id: str = Field(description="Unique kebab-case identifier, e.g., def-zen-vyomrak")
    sector: Literal[
        "Defense",
        "Manufacturing",
        "Tech",
        "Agri",
        "Recycling",
        "Aerospace",
        "Drones",
    ]
    company: str = Field(description="Indian company, startup, or R&D institution name and city")
    title: str = Field(description="Specific technology, product, system, or milestone name")
    date: str = Field(description="Announcement or milestone date, e.g., Dec 14, 2026")
    is_latest: bool = Field(description="True if announced or launched within the last 48 hours")
    status: str = Field(description="Short 1-3 word stage badge, e.g., Launched, Unveiled, Operational")
    schematic: Literal["drone", "rifle", "magnet", "chip", "agri", "recycle", "rocket"]
    summary: str = Field(description="2-3 sentence technical overview with concrete figures and capabilities")
    specs: list[str] = Field(description="3 concise bullet strings with verified specs, capacity, or metrics")
    source_title: str = Field(description="Publisher or official source name")
    source_url: str = Field(description="Direct HTTPS URL to the supporting source")


class DailyBriefing(BaseModel):
    briefing_date: str
    generated_at_ist: str
    edition_label: str
    items: list[TechItem]


PROMPT = f"""
Today's date in India (IST) is {today_str}.
Search the web for the newest technologies, hardware systems, AI models, industrial plants, circular materials, orbital/space systems, and UAV/defense breakthroughs developed by Indian companies across these 7 sectors:
1. Manufacturing
2. Defense
3. Tech
4. Agri
5. Recycling
6. Aerospace
7. Drones

Prioritize announcements, launches, trials, and industrial milestones from the past 24 to 72 hours leading up to {today_str}. For any sector without a brand-new announcement in the past 24 hours, include the most recent verified December 2026 Indian company technology development in that sector so all 7 sectors are represented (8 to 12 items total).

Rules:
- Only include verified developments from Indian companies, Indian joint ventures, or Indian R&D/industrial programs.
- Use concrete technical specifications, capacities, ranges, or funding/scale figures from search results.
- Set briefing_date to "{today_str}", generated_at_ist to "{timestamp_ist}", and edition_label to "{edition_str}".
"""


def main():
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    config = types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
        response_mime_type="application/json",
        response_schema=DailyBriefing,
        temperature=0.2,
    )

    last_error = None
    for model_name in ("gemini-4-hydrogen", "gemini-3.8-flash"):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=PROMPT,
                config=config,
            )
            parsed = json.loads(response.text)
            parsed["briefing_date"] = today_str
            parsed["generated_at_ist"] = timestamp_ist
            parsed["edition_label"] = edition_str

            with open("data.json", "w", encoding="utf-8") as f:
                json.dump(parsed, f, indent=2, ensure_ascii=False)
            print(f"Successfully updated data.json using {model_name} with {len(parsed.get('items', []))} items.")
            return
        except Exception as err:
            last_error = err
            print(f"Model {model_name} failed: {err}")

    raise RuntimeError(f"All Gemini models failed: {last_error}")


if __name__ == "__main__":
    main()
