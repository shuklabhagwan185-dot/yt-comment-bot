import os
import sys
import time
import requests

YT_CLIENT_ID = os.environ["YT_CLIENT_ID"]
YT_CLIENT_SECRET = os.environ["YT_CLIENT_SECRET"]
YT_REFRESH_TOKEN = os.environ["YT_REFRESH_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

# ---- Quota safety ----
# YouTube daily quota = 10,000 units. comments.insert = 50 units.
# Worst case per day (48 runs): 48 * 3 * 50 = 7,200 units for replies
# + 48 * ~17 units for reading = ~816  => ~8,000 total, under 10,000.
MAX_REPLIES_PER_RUN = 3
MAX_VIDEOS_TO_CHECK = 15
COMMENTS_PER_VIDEO = 30
MAX_FAILED_POSTS = 2
REQUEST_TIMEOUT = 12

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
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)


class QuotaExceeded(Exception):
    pass


def check_quota(resp: requests.Response) -> None:
    if resp.status_code == 403 and (
        "quotaExceeded" in resp.text or "dailyLimitExceeded" in resp.text
    ):
        raise QuotaExceeded(resp.text)


def get_yt_access_token() -> str:
    resp = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": YT_CLIENT_ID,
            "client_secret": YT_CLIENT_SECRET,
            "refresh_token": YT_REFRESH_TOKEN,
            "grant_type": "refresh_token",
        },
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def yt_get(url: str, access_token: str, params: dict) -> dict:
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
        params=params,
        timeout=20,
    )
    check_quota(resp)
    resp.raise_for_status()
    return resp.json()


def get_channel_info(access_token: str) -> tuple[str, str]:
    """1 unit. Returns (channel_id, uploads_playlist_id)."""
    data = yt_get(
        "https://www.googleapis.com/youtube/v3/channels",
        access_token,
        {"part": "id,contentDetails", "mine": "true"},
    )
    items = data.get("items", [])
    if not items:
        raise RuntimeError("Is Google account par koi YouTube channel nahi mila.")
    channel_id = items[0]["id"]
    uploads = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    return channel_id, uploads


def get_recent_videos(access_token: str, uploads_playlist: str) -> list[tuple[str, str]]:
    """1 unit. Sabse naya video pehle, phir purane."""
    data = yt_get(
        "https://www.googleapis.com/youtube/v3/playlistItems",
        access_token,
        {
            "part": "snippet,contentDetails",
            "playlistId": uploads_playlist,
            "maxResults": MAX_VIDEOS_TO_CHECK,
        },
    )
    videos = []
    for item in data.get("items", []):
        sn = item.get("snippet", {})
        vid = sn.get("resourceId", {}).get("videoId")
        title = sn.get("title", "YouTube Short")
        published = item.get("contentDetails", {}).get("videoPublishedAt", "")
        if vid and title not in ("Private video", "Deleted video"):
            videos.append((vid, title, published))
    videos.sort(key=lambda v: v[2], reverse=True)
    return [(v[0], v[1]) for v in videos]


def is_usable_model(model_name: str) -> bool:
    low = model_name.lower()
    return not any(k in low for k in SKIP_KEYWORDS)


def get_available_gemini_models() -> list[str]:
    preferred = [
        "models/gemini-flash-latest",
        "models/gemini-flash-lite-latest",
        "models/gemini-2.0-flash",
        "models/gemini-2.0-flash-lite",
        "models/gemini-1.5-flash",
    ]
    try:
        resp = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}",
            timeout=15,
        )
        if resp.ok:
            supported = []
            for m in resp.json().get("models", []):
                methods = m.get("supportedGenerationMethods", [])
                name = m.get("name", "")
                if "generateContent" in methods and name and is_usable_model(name):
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
ACTIVE_MODEL: str | None = None


def call_gemini(model_path: str, prompt: str) -> str | None:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent"
        f"?key={GEMINI_API_KEY}"
    )
    for attempt in range(2):
        try:
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code in (400, 404, 429):
                return None
            if resp.status_code == 503 and attempt == 0:
                time.sleep(1)
                continue
            if resp.status_code == 503:
                return None
            resp.raise_for_status()
            candidates = resp.json().get("candidates", [])
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
            if text:
                return text[:450]
            return None
        except requests.RequestException:
            if attempt == 0:
                time.sleep(1)
                continue
            return None
    return None


def generate_reply(comment_text: str, video_title: str) -> str:
    global GEMINI_MODELS_CACHE, ACTIVE_MODEL
    if GEMINI_MODELS_CACHE is None:
        GEMINI_MODELS_CACHE = get_available_gemini_models()

    prompt = (
        "Tu YouTube Shorts channel ka creator hai. "
        "Neeche diye gaye viewer ke comment ka ek short, natural, friendly Hinglish reply likh "
        "(1 se 2 line, bina over-dramatic lage, 1-2 relevant emojis max). "
        "Agar comment copycat/spam lage toh polite aur crisp raho.\n\n"
        f"Video Title: {video_title}\n"
        f"Comment: {comment_text}\n"
        "Sirf reply text likh:"
    )

    if ACTIVE_MODEL:
        res = call_gemini(ACTIVE_MODEL, prompt)
        if res:
            return res
        ACTIVE_MODEL = None

    for full_model_name in GEMINI_MODELS_CACHE:
        model_path = (
            full_model_name
            if full_model_name.startswith("models/")
            else f"models/{full_model_name}"
        )
        res = call_gemini(model_path, prompt)
        if res:
            ACTIVE_MODEL = model_path
            print(f"Using fast model: {ACTIVE_MODEL}")
            return res

    return "Thanks for watching bhai! 🔥"


def post_reply(access_token: str, parent_comment_id: str, reply_text: str) -> bool:
    """50 units. Returns True on success, False on a normal failure."""
    resp = requests.post(
        "https://www.googleapis.com/youtube/v3/comments?part=snippet",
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
        timeout=20,
    )
    check_quota(resp)
    if not resp.ok:
        print("Reply error:", resp.status_code, resp.text)
        return False
    return True


def run() -> None:
    access_token = get_yt_access_token()
    channel_id, uploads_playlist = get_channel_info(access_token)
    videos = get_recent_videos(access_token, uploads_playlist)
    print(f"Channel ID: {channel_id} | Videos checked: {len(videos)}")

    attempts = 0
    replies_sent = 0
    failures = 0

    # videos list already newest video -> oldest video order mein hai
    for vid, video_title in videos:
        if attempts >= MAX_REPLIES_PER_RUN or failures >= MAX_FAILED_POSTS:
            break

        try:
            threads = yt_get(
                "https://www.googleapis.com/youtube/v3/commentThreads",
                access_token,
                {
                    "part": "snippet,replies",
                    "videoId": vid,
                    "maxResults": COMMENTS_PER_VIDEO,
                    "textFormat": "plainText",
                },
            )
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else None
            body = e.response.text if e.response is not None else ""
            if code == 404 or (code == 403 and "commentsDisabled" in body):
                print(f"Comments unavailable on video {vid}, skipping.")
                continue
            raise

        for thread in threads.get("items", []):
            if attempts >= MAX_REPLIES_PER_RUN or failures >= MAX_FAILED_POSTS:
                break

            top = thread["snippet"]["topLevelComment"]
            top_snippet = top["snippet"]
            author_channel_id = top_snippet.get("authorChannelId", {}).get("value", "")
            if author_channel_id == channel_id:
                continue

            replies = thread.get("replies", {}).get("comments", [])
            total_replies = thread["snippet"].get("totalReplyCount", 0)

            already_replied = any(
                r["snippet"].get("authorChannelId", {}).get("value", "") == channel_id
                for r in replies
            )
            if already_replied:
                continue

            # Thread mein saare replies load nahi hue, toh pakka nahi pata
            # ki hum reply kar chuke hain ya nahi. Double reply se bachne ke liye skip.
            if total_replies > len(replies):
                continue

            comment_text = top_snippet.get("textDisplay", "").strip()
            if not comment_text:
                continue

            reply_text = generate_reply(comment_text, video_title)
            attempts += 1
            if post_reply(access_token, top["id"], reply_text):
                replies_sent += 1
                print(f"Replied on {vid}: '{comment_text[:40]}' -> '{reply_text}'")
            else:
                failures += 1
            time.sleep(1)

    print(f"Done. Replies posted: {replies_sent} | Failed: {failures}")


def main() -> None:
    try:
        run()
    except QuotaExceeded:
        print("YouTube daily quota khatam. Agle reset tak bot ruk gaya, koi dikkat nahi.")
        sys.exit(0)


if __name__ == "__main__":
    main()
