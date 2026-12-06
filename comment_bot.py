import os
import time
import requests

YT_CLIENT_ID = os.environ["YT_CLIENT_ID"]
YT_CLIENT_SECRET = os.environ["YT_CLIENT_SECRET"]
YT_REFRESH_TOKEN = os.environ["YT_REFRESH_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

MAX_REPLIES_PER_RUN = 10
MAX_VIDEOS_TO_CHECK = 10

SKIP_KEYWORDS = (
    "-tts",
    "-image",
    "imagen",
    "veo",
    "lyria",
    "robotics",
    "computer-use",
    "transcribe",
    "deep-research",
)


def get_yt_access_token() -> str:
    resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": YT_CLIENT_ID,
            "client_secret": YT_CLIENT_SECRET,
            "refresh_token": YT_REFRESH_TOKEN,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def yt_get(url: str, access_token: str, params: dict) -> dict:
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
        params=params,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def get_my_channel_id(access_token: str) -> str:
    data = yt_get(
        "https://www.googleapis.com/youtube/v3/channels",
        access_token,
        {"part": "id", "mine": "true"},
    )
    items = data.get("items", [])
    if not items:
        raise RuntimeError("Is Google account par koi YouTube channel nahi mila.")
    return items[0]["id"]


def get_recent_video_ids(access_token: str, channel_id: str) -> list[str]:
    data = yt_get(
        "https://www.googleapis.com/youtube/v3/search",
        access_token,
        {
            "part": "id",
            "channelId": channel_id,
            "type": "video",
            "order": "date",
            "maxResults": MAX_VIDEOS_TO_CHECK,
        },
    )
    return [
        item["id"]["videoId"]
        for item in data.get("items", [])
        if item.get("id", {}).get("videoId")
    ]


def is_text_model(model_name: str) -> bool:
    low = model_name.lower()
    return not any(k in low for k in SKIP_KEYWORDS)


def get_available_gemini_models() -> list[str]:
    preferred = [
        "models/gemini-2.5-flash",
        "models/gemini-2.5-flash-lite",
        "models/gemini-2.0-flash",
        "models/gemini-2.0-flash-lite",
        "models/gemini-1.5-flash",
    ]
    try:
        resp = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}",
            timeout=20,
        )
        if resp.ok:
            supported = []
            for m in resp.json().get("models", []):
                methods = m.get("supportedGenerationMethods", [])
                name = m.get("name", "")
                if "generateContent" in methods and name and is_text_model(name):
                    supported.append(name)
            ordered = [p for p in preferred if p in supported]
            for s in supported:
                if s not in ordered and "flash" in s.lower():
                    ordered.append(s)
            for s in supported:
                if s not in ordered:
                    ordered.append(s)
            if ordered:
                return ordered
    except requests.RequestException:
        pass
    return preferred


GEMINI_MODELS_CACHE: list[str] | None = None


def generate_reply(comment_text: str, video_title: str) -> str:
    global GEMINI_MODELS_CACHE
    if GEMINI_MODELS_CACHE is None:
        GEMINI_MODELS_CACHE = get_available_gemini_models()
        print("Text Gemini models:", GEMINI_MODELS_CACHE)

    prompt = (
        "Tu YouTube Shorts channel ka creator hai. "
        "Neeche diye gaye viewer ke comment ka ek short, natural, friendly Hinglish reply likh "
        "(1 se 2 line, bina over-dramatic lage, 1-2 relevant emojis max). "
        "Agar comment copycat/spam lage toh polite aur crisp raho.\n\n"
        f"Video Title: {video_title}\n"
        f"Comment: {comment_text}\n"
        "Sirf reply text likh:"
    )

    for full_model_name in GEMINI_MODELS_CACHE:
        model_path = (
            full_model_name
            if full_model_name.startswith("models/")
            else f"models/{full_model_name}"
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent"
            f"?key={GEMINI_API_KEY}"
        )
        for attempt in range(2):
            try:
                resp = requests.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=30,
                )
                if resp.status_code in (400, 404, 429):
                    print(f"Skipping {model_path} due to HTTP {resp.status_code}")
                    break
                if resp.status_code == 503 and attempt == 0:
                    print(f"503 on {model_path}, retrying in 2s...")
                    time.sleep(2)
                    continue
                if resp.status_code == 503:
                    print(f"Skipping {model_path} due to HTTP 503")
                    break
                resp.raise_for_status()
                candidates = resp.json().get("candidates", [])
                if not candidates:
                    break
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text[:450]
                break
            except requests.RequestException as e:
                print(f"Error on {model_path}: {e}")
                break

    return "Thanks for watching bhai! 🔥"


def post_reply(access_token: str, parent_comment_id: str, reply_text: str) -> None:
    url = "https://www.googleapis.com/youtube/v3/comments?part=snippet"
    resp = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        json={
            "snippet": {
                "parentId": parent_comment_id,
                "textOriginal": reply_text,
            }
        },
        timeout=30,
    )
    if not resp.ok:
        print("Reply error:", resp.status_code, resp.text)
    resp.raise_for_status()


def main() -> None:
    access_token = get_yt_access_token()
    channel_id = get_my_channel_id(access_token)
    video_ids = get_recent_video_ids(access_token, channel_id)
    print(f"Channel ID: {channel_id} | Videos checked: {len(video_ids)}")

    replies_sent = 0
    for vid in video_ids:
        if replies_sent >= MAX_REPLIES_PER_RUN:
            break

        vid_info = yt_get(
            "https://www.googleapis.com/youtube/v3/videos",
            access_token,
            {"part": "snippet", "id": vid},
        )
        v_items = vid_info.get("items", [])
        video_title = v_items[0]["snippet"]["title"] if v_items else "YouTube Short"

        try:
            threads = yt_get(
                "https://www.googleapis.com/youtube/v3/commentThreads",
                access_token,
                {
                    "part": "snippet,replies",
                    "videoId": vid,
                    "maxResults": 30,
                    "textFormat": "plainText",
                },
            )
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 403:
                print(f"Comments disabled on video {vid}, skipping.")
                continue
            raise

        for thread in threads.get("items", []):
            if replies_sent >= MAX_REPLIES_PER_RUN:
                break

            top_snippet = thread["snippet"]["topLevelComment"]["snippet"]
            author_channel_id = (
                top_snippet.get("authorChannelId", {}).get("value", "")
            )
            if author_channel_id == channel_id:
                continue

            already_replied = False
            for r in thread.get("replies", {}).get("comments", []):
                r_auth = r["snippet"].get("authorChannelId", {}).get("value", "")
                if r_auth == channel_id:
                    already_replied = True
                    break

            if already_replied:
                continue

            comment_id = thread["snippet"]["topLevelComment"]["id"]
            comment_text = top_snippet.get("textDisplay", "").strip()
            if not comment_text:
                continue

            reply_text = generate_reply(comment_text, video_title)
            post_reply(access_token, comment_id, reply_text)
            replies_sent += 1
            print(f"Replied on {vid}: '{comment_text[:40]}' -> '{reply_text}'")
            time.sleep(2)

    print(f"Done. Total replies posted: {replies_sent}")


if __name__ == "__main__":
    main()
    
