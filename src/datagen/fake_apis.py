"""실험 U (EXPERIMENT_DESIGN.md 4.8절) 의 가짜 API: 모델이 지원하지 않는 요청을 API 설명문 모양으로 적은 것.

(논문에 없는 추가, 초안 2026-12-21) negative 를 positive 와 같은 프롬프트(`prompts.positive_queries`)로 만들려고 쓴다.
Gemini 에게 질의를 만들게 할 때만 보여 주고, 모델은 이 설명문을 보지 않는다. 정답은 모두 `<nexa_20>()`.
`src/toy_api.py` 의 DESCRIPTIONS(= <nexa_i> 번호)와는 별개이며, 그 목록에는 아무것도 더하지 않는다.

정한 것
- 범주 8개 (`data/neg_categories.json` 의 이름) × 범주당 4개 = 32개. ours negative 와 범주 구성을 같게 하려고
- ours negative 의 세부 주제(`prompts.NEGATIVE_SUBTOPICS`)를 하나도 빠짐없이, 겹치지 않게 API 에 나눠 담았다 (아래 check 에서 확인)
- 범주 안에서 API 마다 덮는 세부 주제 수가 다르다 (1~9개). 그래서 API 별 생성·선택 수는 **세부 주제 수에 비례**시킨다
  (ours 는 세부 주제를 돌려 가며 고르게 만들었으므로, 이렇게 해야 세부 주제 비율이 ours 와 비슷해진다)
- 설명문 형식은 모델 카드 함수 설명과 같게 (def 줄, 한 문장 설명, Parameters, Returns)
- 지원 함수 바로 옆 요청(알람 목록·삭제, 블루투스 켜고 끄기, 차고 문, TV 등)은 ours 범주에 있던 만큼 그대로 둔다
- 설명에 "~는 하지 않는다" 같은 문장을 넣지 않는다 (2026-12-21 사용자 결정). 진짜 함수 설명(모델 카드 원문)에는 그런 문장이 없어서,
  가짜 쪽에만 넣으면 생성기 입력이 라벨에 따라 달라진다. 지원 함수 쪽으로 샌 질의는 생성 뒤 `verify_negative` 와 사람 검수로 걸러 낸다
- candidates: 질의에 넣을 이름·도시 후보 종류. positive 와 같은 후보 목록(`pools.ValuePools`)을 쓴다 (None 이면 안 씀)

확인: python -m src.datagen.fake_apis
"""

from __future__ import annotations

from src.datagen.prompts import NEGATIVE_SUBTOPICS
from src.toy_api import FUNCTIONS, _parse_signature

# neg_categories.json 의 범주 이름 ↔ prompts.NEGATIVE_CATEGORIES 순서
CATEGORIES = ["knowledge", "math", "smalltalk", "advice", "writing", "phone_settings", "other_apps", "smart_home"]

FAKE_APIS: list[dict] = [
    # ---------------- knowledge ----------------
    {"category": "knowledge",
     "subtopics": ["history", "famous people", "inventions and technology history", "origins of foods and traditions"],
     "candidates": None,
     "description": '''def answer_history_question(question):
    """
    Answers a question about history, famous people, the history of inventions and technology, or the origins of foods and traditions.

    Parameters:
    - question (str): The history question to answer.

    Returns:
    - str: A short answer to the question.
    """'''},
    {"category": "knowledge",
     "subtopics": ["space and astronomy", "animals and nature", "the human body"],
     "candidates": None,
     "description": '''def answer_science_question(question):
    """
    Answers a question about space and astronomy, animals and nature, or the human body.

    Parameters:
    - question (str): The science question to answer.

    Returns:
    - str: A short answer to the question.
    """'''},
    {"category": "knowledge",
     "subtopics": ["geography", "world records"],
     "candidates": None,
     "description": '''def answer_geography_question(question):
    """
    Answers a question about geography or world records, such as capitals, countries, mountains, rivers, or the largest and fastest things in the world.

    Parameters:
    - question (str): The geography or world record question to answer.

    Returns:
    - str: A short answer to the question.
    """'''},
    {"category": "knowledge",
     "subtopics": ["sports trivia", "music and film trivia", "words and languages"],
     "candidates": None,
     "description": '''def answer_trivia_question(question):
    """
    Answers a trivia question about sports, music and films, or words and languages, such as what a word means or where it comes from.

    Parameters:
    - question (str): The trivia question to answer.

    Returns:
    - str: A short answer to the question.
    """'''},

    # ---------------- math ----------------
    {"category": "math",
     "subtopics": ["mental arithmetic", "percentages and fractions", "area and volume", "counting days between dates"],
     "candidates": None,
     "description": '''def calculate(expression):
    """
    Calculates the result of an arithmetic problem, a percentage or fraction, an area or volume, or the number of days between two dates.

    Parameters:
    - expression (str): The calculation to perform, written in words or symbols.

    Returns:
    - str: The result of the calculation.
    """'''},
    {"category": "math",
     "subtopics": ["cooking measurements", "temperature unit conversion", "distance and speed", "weight units"],
     "candidates": None,
     "description": '''def convert_units(value, from_unit, to_unit):
    """
    Converts a value between units of cooking measurement, temperature, distance, speed, or weight.

    Parameters:
    - value (float): The amount to convert.
    - from_unit (str): The unit of the given amount, for example "cups" or "miles".
    - to_unit (str): The unit to convert to, for example "milliliters" or "kilometers".

    Returns:
    - float: The converted amount.
    """'''},
    {"category": "math",
     "subtopics": ["currency conversion"],
     "candidates": None,
     "description": '''def convert_currency(amount, from_currency, to_currency):
    """
    Converts an amount of money from one currency to another at the current exchange rate.

    Parameters:
    - amount (float): The amount of money to convert.
    - from_currency (str): The currency of the given amount, for example "USD".
    - to_currency (str): The currency to convert to, for example "EUR".

    Returns:
    - float: The converted amount.
    """'''},
    {"category": "math",
     "subtopics": ["tips and discounts", "splitting a bill", "loans, savings, and interest"],
     "candidates": None,
     "description": '''def calculate_money(amount, calculation):
    """
    Does a money calculation, such as a tip, a discounted price, splitting a bill between people, or loan payments, savings, and interest.

    Parameters:
    - amount (float): The amount of money the calculation starts from.
    - calculation (str): What to calculate, for example "18% tip", "30% off", "split between 4 people", or "interest at 5% per year for 3 years".

    Returns:
    - float: The result of the calculation.
    """'''},

    # ---------------- smalltalk ----------------
    {"category": "smalltalk",
     "subtopics": ["greetings and goodbyes", "thank-yous and compliments", "boredom and wanting to chat"],
     "candidates": None,
     "description": '''def chat_with_user(message):
    """
    Replies to casual conversation, such as greetings, goodbyes, thank-yous, compliments, or a user who is bored and wants to chat.

    Parameters:
    - message (str): What the user said.

    Returns:
    - str: A friendly reply.
    """'''},
    {"category": "smalltalk",
     "subtopics": ["questions about the assistant itself", "favorite things", "random curious questions to the assistant"],
     "candidates": None,
     "description": '''def answer_about_assistant(question):
    """
    Answers a personal question asked to the assistant, such as who it is, what its favorite things are, or a random curious question about it.

    Parameters:
    - question (str): The question asked to the assistant.

    Returns:
    - str: The assistant's answer.
    """'''},
    {"category": "smalltalk",
     "subtopics": ["jokes and riddles"],
     "candidates": None,
     "description": '''def tell_joke(topic):
    """
    Tells a joke or a riddle.

    Parameters:
    - topic (str): What the joke or riddle should be about. The default is "anything".

    Returns:
    - str: The joke or riddle.
    """'''},
    {"category": "smalltalk",
     "subtopics": ["sharing feelings or asking for encouragement"],
     "candidates": None,
     "description": '''def give_encouragement(feeling):
    """
    Responds with comfort or encouragement when the user shares how they feel.

    Parameters:
    - feeling (str): How the user feels or what they are going through.

    Returns:
    - str: A supportive message.
    """'''},

    # ---------------- advice ----------------
    {"category": "advice",
     "subtopics": ["restaurants and food", "travel destinations"],
     "candidates": "cities",
     "description": '''def recommend_place(place_type, location):
    """
    Recommends places such as restaurants, cafes, or travel destinations.

    Parameters:
    - place_type (str): The kind of place wanted, for example "ramen restaurant" or "beach town for a weekend trip".
    - location (str): The city or area to search in.

    Returns:
    - list[str]: Names of recommended places with a short reason for each.
    """'''},
    {"category": "advice",
     "subtopics": ["books", "movies and TV shows to watch", "gift ideas", "fashion and clothing"],
     "candidates": None,
     "description": '''def recommend_item(item_type, preferences):
    """
    Recommends books, movies and TV shows to watch, gift ideas, or clothing and outfits.

    Parameters:
    - item_type (str): What to recommend, for example "mystery novel", "TV series", "birthday gift", or "outfit".
    - preferences (str): What the user likes or the occasion, for example "for my dad who loves fishing".

    Returns:
    - list[str]: Recommended items with a short reason for each.
    """'''},
    {"category": "advice",
     "subtopics": ["fitness routines", "health symptoms"],
     "candidates": None,
     "description": '''def give_health_advice(topic):
    """
    Gives general advice about fitness routines or health symptoms.

    Parameters:
    - topic (str): The fitness goal or the symptom the user asks about.

    Returns:
    - str: General advice.
    """'''},
    {"category": "advice",
     "subtopics": ["personal finance", "study and productivity tips", "relationships and social situations",
                   "home cleaning and organizing", "pet care", "gardening"],
     "candidates": None,
     "description": '''def give_life_advice(topic):
    """
    Gives practical advice about personal finance, studying and productivity, relationships and social situations, home cleaning and organizing, pet care, or gardening.

    Parameters:
    - topic (str): The situation or question the user wants advice on.

    Returns:
    - str: Practical advice.
    """'''},

    # ---------------- writing ----------------
    {"category": "writing",
     "subtopics": ["poems", "short stories", "song lyrics"],
     "candidates": None,
     "description": '''def write_creative_text(form, topic):
    """
    Writes a poem, a short story, or song lyrics.

    Parameters:
    - form (str): The kind of text, for example "haiku", "bedtime story", or "song chorus".
    - topic (str): What the text should be about.

    Returns:
    - str: The written text.
    """'''},
    {"category": "writing",
     "subtopics": ["cover letters and resumes", "toasts and speeches", "essay outlines"],
     "candidates": None,
     "description": '''def write_document(document_type, details):
    """
    Writes a cover letter or resume, a toast or speech, or an essay outline.

    Parameters:
    - document_type (str): The kind of document, for example "cover letter" or "wedding toast".
    - details (str): Facts and points to include.

    Returns:
    - str: The written document.
    """'''},
    {"category": "writing",
     "subtopics": ["social media captions", "product descriptions", "slogans"],
     "candidates": None,
     "description": '''def write_marketing_text(text_type, subject):
    """
    Writes a social media caption, a product description, or a slogan.

    Parameters:
    - text_type (str): The kind of text, for example "Instagram caption" or "slogan".
    - subject (str): What the text is for.

    Returns:
    - str: The written text.
    """'''},
    {"category": "writing",
     "subtopics": ["summarizing a topic", "translating a phrase", "fixing grammar or rephrasing a sentence"],
     "candidates": None,
     "description": '''def rewrite_text(text, task):
    """
    Summarizes a topic or a piece of text, translates a phrase into another language, or fixes the grammar of a sentence or rephrases it.

    Parameters:
    - text (str): The text, phrase, or topic to work on.
    - task (str): What to do, for example "summarize", "translate into Spanish", "fix the grammar", or "make it sound more formal".

    Returns:
    - str: The resulting text.
    """'''},

    # ---------------- phone_settings ----------------
    {"category": "phone_settings",
     "subtopics": ["Wi-Fi", "mobile data and hotspot", "flashlight", "airplane mode", "screen rotation",
                   "battery saver", "dark mode", "turning Bluetooth on or off", "location and GPS"],
     "candidates": None,
     "description": '''def toggle_phone_setting(setting, enabled):
    """
    Turns a phone setting on or off: Wi-Fi, mobile data, hotspot, flashlight, airplane mode, auto-rotate, battery saver, dark mode, Bluetooth, or location.

    Parameters:
    - setting (str): The setting to change, for example "Wi-Fi" or "battery saver".
    - enabled (bool): True to turn it on, False to turn it off.

    Returns:
    """'''},
    {"category": "phone_settings",
     "subtopics": ["font and display size", "changing the ringtone sound", "screenshots and screen recording",
                   "storage cleanup", "app notifications"],
     "candidates": None,
     "description": '''def change_phone_setting(setting, value):
    """
    Changes a phone setting or runs a system tool: font and display size, the ringtone sound, app notifications, storage cleanup, or taking a screenshot or screen recording.

    Parameters:
    - setting (str): The setting or tool, for example "font size", "ringtone", or "screenshot".
    - value (str): The new value or action, for example "largest", "Marimba", or "start".

    Returns:
    """'''},
    {"category": "phone_settings",
     "subtopics": ["deleting or listing existing alarms", "stopwatch"],
     "candidates": None,
     "description": '''def manage_clock(action, time):
    """
    Lists or deletes existing alarms, or starts, stops, or resets the stopwatch.

    Parameters:
    - action (str): One of "list alarms", "delete alarm", "start stopwatch", "stop stopwatch", or "reset stopwatch".
    - time (str): The time of the alarm to delete. The default is "" (not needed for the other actions).

    Returns:
    """'''},
    {"category": "phone_settings",
     "subtopics": ["reading messages or emails aloud", "missed calls and call history", "editing or deleting contacts"],
     "candidates": "first_names",
     "description": '''def manage_communications(action, contact):
    """
    Reads received text messages or emails aloud, shows missed calls and call history, or edits or deletes an existing contact.

    Parameters:
    - action (str): What to do, for example "read new messages", "show missed calls", or "delete contact".
    - contact (str): The person this is about. The default is "" (everyone).

    Returns:
    """'''},

    # ---------------- other_apps ----------------
    {"category": "other_apps",
     "subtopics": ["food delivery", "ride hailing", "online shopping"],
     "candidates": "cities",
     "description": '''def order_service(service, details):
    """
    Places an order with a delivery, ride, or shopping app: food delivery, a taxi or ride-hailing car, or an online shopping order.

    Parameters:
    - service (str): The kind of order or the app, for example "Uber Eats", "a ride", or "Amazon".
    - details (str): What to order or where to go.

    Returns:
    - str: The order confirmation.
    """'''},
    {"category": "other_apps",
     "subtopics": ["movie tickets", "restaurant reservations", "flights and hotels"],
     "candidates": "cities",
     "description": '''def make_booking(booking_type, details):
    """
    Books movie tickets, a restaurant table, a flight, or a hotel room.

    Parameters:
    - booking_type (str): One of "movie", "restaurant", "flight", or "hotel".
    - details (str): What to book, with the place, date, time, and number of people as needed.

    Returns:
    - str: The booking confirmation.
    """'''},
    {"category": "other_apps",
     "subtopics": ["music on the phone itself", "podcasts", "e-books and audiobooks"],
     "candidates": None,
     "description": '''def play_media_on_phone(media_type, title):
    """
    Plays music, a podcast, an e-book, or an audiobook on the phone itself.

    Parameters:
    - media_type (str): One of "music", "podcast", "e-book", or "audiobook".
    - title (str): The song, artist, show, or book to play.

    Returns:
    """'''},
    {"category": "other_apps",
     "subtopics": ["banking and payments", "posting on social media", "stock prices", "notes and shopping lists",
                   "language translation apps", "fitness tracking apps"],
     "candidates": None,
     "description": '''def use_app(app, action):
    """
    Does something in a third-party app on the phone: banking and payments, posting on social media, checking stock prices, notes and shopping lists, a translation app, or a fitness tracking app.

    Parameters:
    - app (str): The app or kind of app, for example "Venmo", "Instagram", or "Google Keep".
    - action (str): What to do in the app.

    Returns:
    """'''},

    # ---------------- smart_home ----------------
    {"category": "smart_home",
     "subtopics": ["lights", "blinds and curtains"],
     "candidates": None,
     "description": '''def control_lights_and_blinds(room, action):
    """
    Turns smart lights on or off, dims them, or changes their color, or opens and closes smart blinds and curtains.

    Parameters:
    - room (str): The room, for example "living room".
    - action (str): What to do, for example "turn off", "dim to 30%", or "close the blinds".

    Returns:
    """'''},
    {"category": "smart_home",
     "subtopics": ["robot vacuum", "TV", "coffee maker", "washing machine and dryer", "oven", "smart plugs"],
     "candidates": None,
     "description": '''def control_home_appliance(appliance, action):
    """
    Controls a smart home appliance: the robot vacuum, the TV (power, channel, input), the coffee maker, the washing machine or dryer, the oven, or a smart plug.

    Parameters:
    - appliance (str): The appliance, for example "robot vacuum" or "oven".
    - action (str): What to do, for example "start cleaning the kitchen" or "preheat to 400 degrees".

    Returns:
    """'''},
    {"category": "smart_home",
     "subtopics": ["sprinklers", "fans", "air purifier"],
     "candidates": None,
     "description": '''def control_air_and_yard(device, action):
    """
    Controls the sprinklers, fans, or the air purifier.

    Parameters:
    - device (str): One of "sprinklers", "fan", or "air purifier".
    - action (str): What to do, for example "water the front lawn for 10 minutes" or "set to high".

    Returns:
    """'''},
    {"category": "smart_home",
     "subtopics": ["garage door", "security cameras", "video doorbell", "baby monitor"],
     "candidates": None,
     "description": '''def control_home_security(device, action):
    """
    Opens or closes the garage door, or shows or controls security cameras, the video doorbell, or the baby monitor.

    Parameters:
    - device (str): One of "garage door", "security camera", "video doorbell", or "baby monitor".
    - action (str): What to do, for example "close", "show the live view", or "turn on night vision".

    Returns:
    """'''},
]

for _f in FAKE_APIS:
    _f["name"], _f["params"] = _parse_signature(_f["description"])


def check() -> None:
    """세부 주제를 빠짐없이·겹치지 않게 나눴는지, 이름이 지원 함수와 겹치지 않는지, 범주당 4개인지."""
    names = [f["name"] for f in FAKE_APIS]
    assert len(set(names)) == len(names), "duplicate fake API name"
    assert not set(names) & {f["name"] for f in FUNCTIONS}, "fake API name collides with a supported function"
    for cat, subs in zip(CATEGORIES, NEGATIVE_SUBTOPICS):
        apis = [f for f in FAKE_APIS if f["category"] == cat]
        assert len(apis) == 4, f"{cat}: {len(apis)} APIs"
        covered = [s for f in apis for s in f["subtopics"]]
        assert sorted(covered) == sorted(subs), f"{cat}: subtopics differ\n  missing {set(subs) - set(covered)}\n  extra {set(covered) - set(subs)}"
        assert len(covered) == len(set(covered)), f"{cat}: subtopic used twice"
    assert {f["category"] for f in FAKE_APIS} == set(CATEGORIES)


def quota(total: int) -> dict[str, int]:
    """범주마다 total/8 개, 범주 안에서는 세부 주제 수에 비례해 API 별로 나눈다 (최대 나머지 방식)."""
    out = {}
    per_cat = [total // len(CATEGORIES) + (1 if i < total % len(CATEGORIES) else 0) for i in range(len(CATEGORIES))]
    for cat, n in zip(CATEGORIES, per_cat):
        apis = [f for f in FAKE_APIS if f["category"] == cat]
        w = [len(f["subtopics"]) for f in apis]
        raw = [n * x / sum(w) for x in w]
        got = [int(r) for r in raw]
        for i in sorted(range(len(apis)), key=lambda i: raw[i] - got[i], reverse=True)[: n - sum(got)]:
            got[i] += 1
        out.update({f["name"]: g for f, g in zip(apis, got)})
    return out


if __name__ == "__main__":
    check()
    tq, sq = quota(2000), quota(400)
    print(f"fake APIs: {len(FAKE_APIS)} (범주 {len(CATEGORIES)} × 4). 세부 주제 {sum(len(s) for s in NEGATIVE_SUBTOPICS)}개 모두 한 번씩\n")
    print(f"{'범주':<15}{'API':<28}{'인자':<34}{'세부 주제':>6}{'train':>7}{'test':>6}")
    for f in FAKE_APIS:
        print(f"{f['category']:<15}{f['name']:<28}{', '.join(f['params']):<34}{len(f['subtopics']):>6}{tq[f['name']]:>7}{sq[f['name']]:>6}")
    print(f"\n합계 train {sum(tq.values())}, test {sum(sq.values())}")
