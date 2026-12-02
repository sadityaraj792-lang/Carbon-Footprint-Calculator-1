"""
AI-Powered Personal Task Agent  (HS01)
======================================
One-file demo: goal -> plan -> step-by-step tool use -> human approval for
irreversible actions.

README (setup)
--------------
1. pip install streamlit openai
2. (Optional) export OPENAI_API_KEY=sk-...      # works offline without it
   (Optional) export OPENAI_MODEL=gpt-4o-mini
   (Optional) export OPENAI_BASE_URL=...        # any OpenAI-compatible/open-source API
3. streamlit run task_agent.py
4. Type a goal, e.g. "Prepare me for tomorrow's client meeting".
   Safe steps run automatically; irreversible steps (send email, create
   calendar event, set reminder) pause until you Approve or Reject.

Architecture diagram
--------------------
  User goal (Streamlit chat)
        |
        v
  +-----------+   JSON plan    +-----------------+
  |  Planner  | -------------> |  Plan (steps)   |
  | LLM / rule|                +--------+--------+
  +-----------+                         |
                                        v
                              +-------------------+
                              |   Agent loop      |<---- context (results of earlier steps)
                              +----+---------+----+
                    safe step      |         |   irreversible step
                                   v         v
                          +-----------+   +------------------+
                          | Tool exec |   | Approval gate UI |
                          +-----+-----+   | Approve / Reject |
                                |         +---------+--------+
                                v                   |
                     Tools: calendar, notes,        v
                     web research, email draft,   Tool exec or skip
                     send email, event, reminder
                                |
                                v
                        Execution log + summary
"""

import json
import os
import re
from datetime import datetime, timedelta

import streamlit as st

# --------------------------------------------------------------------------
# Mock data stores (replace with real Google Calendar / Notion / Gmail APIs)
# --------------------------------------------------------------------------
TOMORROW = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

CALENDAR = [
    {"date": TOMORROW, "time": "10:00", "title": "Client meeting - Acme Corp"},
    {"date": TOMORROW, "time": "14:00", "title": "Team sync"},
    {"date": TOMORROW, "time": "16:30", "title": "1:1 with manager"},
]
NOTES = [
    {"title": "Acme Corp", "text": "Acme wants Q3 pricing options. Contact: Dana (dana@acme.com). Concern: onboarding time."},
    {"title": "Project Atlas", "text": "Atlas milestone 2 shipped. Next: performance benchmarks."},
    {"title": "Ideas", "text": "Offer Acme a 30-day pilot with dedicated onboarding."},
]


# --------------------------------------------------------------------------
# Tools. `irreversible=True` means the agent MUST ask before running them.
# --------------------------------------------------------------------------
def t_calendar_list_events(date=TOMORROW, **_):
    ev = [e for e in CALENDAR if e["date"] == date]
    if not ev:
        return f"No events on {date}."
    return "\n".join(f"{e['time']} - {e['title']}" for e in ev)


def t_notes_search(query="", **_):
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    hits = [n for n in NOTES if any(w in (n["title"] + " " + n["text"]).lower() for w in words)]
    if not hits:
        return "No matching notes."
    return "\n".join(f"[{n['title']}] {n['text']}" for n in hits)


def t_web_research(topic="", **_):
    # Mocked. Swap in a real search API (Tavily, SerpAPI, DuckDuckGo...) here.
    return (
        f"Research summary for '{topic}': (1) review the client's recent news and goals, "
        "(2) prepare 2-3 pricing/pilot options, (3) list open risks and questions, "
        "(4) agree on clear next steps before ending the meeting."
    )


def t_draft_email(to="", subject="", body="", **_):
    st.session_state.drafts.append({"to": to, "subject": subject, "body": body})
    return f"Draft saved -> To: {to} | Subject: {subject}"


def t_send_email(to="", subject="", body="", **_):
    st.session_state.sent.append({"to": to, "subject": subject, "body": body})
    return f"Email SENT to {to} (subject: {subject})"


def t_create_calendar_event(date=TOMORROW, time="09:00", title="Prep", **_):
    CALENDAR.append({"date": date, "time": time, "title": title})
    return f"Event created: {date} {time} - {title}"


def t_set_reminder(when="", text="", **_):
    st.session_state.reminders.append({"when": when, "text": text})
    return f"Reminder set for {when}: {text}"


TOOLS = {
    "calendar_list_events": dict(fn=t_calendar_list_events, irreversible=False, doc="args: date (YYYY-MM-DD). Lists events."),
    "notes_search": dict(fn=t_notes_search, irreversible=False, doc="args: query. Searches personal notes."),
    "web_research": dict(fn=t_web_research, irreversible=False, doc="args: topic. Returns research summary."),
    "draft_email": dict(fn=t_draft_email, irreversible=False, doc="args: to, subject, body. Saves a draft only."),
    "send_email": dict(fn=t_send_email, irreversible=True, doc="args: to, subject, body. Sends an email."),
    "create_calendar_event": dict(fn=t_create_calendar_event, irreversible=True, doc="args: date, time (HH:MM), title."),
    "set_reminder": dict(fn=t_set_reminder, irreversible=True, doc="args: when, text."),
}


# --------------------------------------------------------------------------
# Planner: LLM (OpenAI-compatible) with a rule-based offline fallback
# --------------------------------------------------------------------------
def llm_client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=key, base_url=os.getenv("OPENAI_BASE_URL") or None)
    except Exception:
        return None


def plan_with_llm(goal):
    client = llm_client()
    if client is None:
        return None
    tool_desc = "\n".join(f"- {k}: {v['doc']}" for k, v in TOOLS.items())
    system = (
        "You are a planning module for a personal task agent. Decompose the user's goal "
        "into 4-7 ordered steps using ONLY these tools:\n" + tool_desc +
        f"\nToday's date is {datetime.now():%Y-%m-%d}; tomorrow is {TOMORROW}. "
        "Use at least 3 tool actions. Later steps may reference earlier results using "
        "the placeholder {context}, which is replaced with prior tool outputs. "
        'Reply with ONLY a JSON list: [{"tool": "...", "args": {...}, "desc": "why"}]'
    )
    try:
        r = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "system", "content": system}, {"role": "user", "content": goal}],
            temperature=0.2,
        )
        text = r.choices[0].message.content.strip()
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
        steps = json.loads(text)
        return [s for s in steps if s.get("tool") in TOOLS]
    except Exception as e:
        st.warning(f"LLM planning failed ({e}); using offline planner.")
        return None


def plan_offline(goal):
    g = goal.lower()
    topic = re.sub(r"^(prepare me for|help me with|plan|prepare)\s*", "", goal, flags=re.I).strip() or goal
    if "meeting" in g or "client" in g:
        return [
            dict(tool="calendar_list_events", args={"date": TOMORROW}, desc="Check tomorrow's schedule"),
            dict(tool="notes_search", args={"query": "client Acme"}, desc="Pull relevant notes"),
            dict(tool="web_research", args={"topic": topic}, desc="Gather talking points"),
            dict(tool="draft_email", args={"to": "dana@acme.com", "subject": "Agenda for tomorrow's meeting",
                                           "body": "Hi Dana,\n\nLooking forward to tomorrow. Proposed agenda:\n{context}\n\nBest,\nMe"},
                 desc="Draft an agenda email (draft only)"),
            dict(tool="create_calendar_event", args={"date": TOMORROW, "time": "09:00", "title": "Prep: client meeting"},
                 desc="Block prep time before the meeting"),
            dict(tool="send_email", args={"to": "dana@acme.com", "subject": "Agenda for tomorrow's meeting",
                                          "body": "Hi Dana, agenda attached. See you tomorrow!"},
                 desc="Send the agenda email"),
        ]
    return [
        dict(tool="notes_search", args={"query": goal}, desc="Look for related notes"),
        dict(tool="web_research", args={"topic": goal}, desc="Research the topic"),
        dict(tool="calendar_list_events", args={"date": TOMORROW}, desc="Check availability"),
        dict(tool="draft_email", args={"to": "me@example.com", "subject": f"Plan: {goal[:50]}", "body": "{context}"},
             desc="Draft a summary email to yourself"),
        dict(tool="set_reminder", args={"when": f"{TOMORROW} 09:00", "text": goal}, desc="Remind you tomorrow morning"),
    ]


def make_plan(goal):
    raw = plan_with_llm(goal) or plan_offline(goal)
    return [
        dict(id=i + 1, tool=s["tool"], args=s.get("args", {}), desc=s.get("desc", ""),
             irreversible=TOOLS[s["tool"]]["irreversible"], status="pending", result="")
        for i, s in enumerate(raw)
    ]


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------
def fill_context(args):
    ctx = "\n".join(f"- {r}" for r in st.session_state.context) or "(none)"
    return {k: (v.replace("{context}", ctx) if isinstance(v, str) else v) for k, v in args.items()}


def run_step(step):
    try:
        out = TOOLS[step["tool"]]["fn"](**fill_context(step["args"]))
        step["status"], step["result"] = "done", out
        st.session_state.context.append(f"{step['tool']}: {out}")
    except Exception as e:
        step["status"], step["result"] = "error", str(e)
    log(f"Step {step['id']} [{step['tool']}] -> {step['status']}: {step['result'][:120]}")


def advance():
    """Run steps until one needs approval or the plan ends."""
    for step in st.session_state.plan:
        if step["status"] == "pending":
            if step["irreversible"]:
                step["status"] = "awaiting"
                log(f"Step {step['id']} [{step['tool']}] is irreversible -> waiting for approval")
                return
            run_step(step)
        elif step["status"] == "awaiting":
            return


def log(msg):
    st.session_state.log.append(f"{datetime.now():%H:%M:%S}  {msg}")


def summary():
    done = [s for s in st.session_state.plan if s["status"] == "done"]
    skipped = [s for s in st.session_state.plan if s["status"] == "rejected"]
    txt = f"Finished. {len(done)} action(s) executed"
    if skipped:
        txt += f", {len(skipped)} rejected by you"
    return txt + "."


# --------------------------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------------------------
st.set_page_config(page_title="Personal Task Agent", page_icon="🤖", layout="wide")

for key, default in dict(plan=[], log=[], context=[], drafts=[], sent=[], reminders=[], goal="", messages=[]).items():
    st.session_state.setdefault(key, default)

st.title("🤖 AI-Powered Personal Task Agent")
mode = "LLM planner" if llm_client() else "Offline rule-based planner (set OPENAI_API_KEY for LLM)"
st.caption(f"Planner: {mode}")

with st.sidebar:
    st.header("Controls")
    if st.button("🔄 Reset session", use_container_width=True):
        for k in ["plan", "log", "context", "drafts", "sent", "reminders", "messages"]:
            st.session_state[k] = []
        st.session_state.goal = ""
        st.rerun()
    st.markdown("**Try:** `Prepare me for tomorrow's client meeting`")
    st.divider()
    st.subheader("📅 Calendar")
    for e in sorted(CALENDAR, key=lambda x: (x["date"], x["time"])):
        st.write(f"{e['date']} {e['time']} - {e['title']}")
    st.subheader("✉️ Drafts / Sent")
    st.write(f"{len(st.session_state.drafts)} draft(s), {len(st.session_state.sent)} sent")
    st.subheader("⏰ Reminders")
    for r in st.session_state.reminders:
        st.write(f"{r['when']} - {r['text']}")

# Chat history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

goal = st.chat_input("Describe your goal...")
if goal:
    st.session_state.update(plan=[], log=[], context=[], goal=goal)
    st.session_state.messages.append({"role": "user", "content": goal})
    with st.spinner("Planning..."):
        st.session_state.plan = make_plan(goal)
    log(f"Goal: {goal}")
    log(f"Plan created with {len(st.session_state.plan)} steps")
    st.session_state.messages.append(
        {"role": "assistant", "content": f"I broke your goal into **{len(st.session_state.plan)} steps**. "
                                         "Safe steps run automatically; I'll ask before anything irreversible."})
    advance()
    st.rerun()

# Plan display + approval gate
ICON = {"pending": "⏳", "awaiting": "🛑", "done": "✅", "rejected": "🚫", "error": "❌"}
if st.session_state.plan:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("📋 Plan & execution")
        for s in st.session_state.plan:
            flag = " ⚠️ irreversible" if s["irreversible"] else ""
            with st.container(border=True):
                st.markdown(f"{ICON[s['status']]} **Step {s['id']}: `{s['tool']}`**{flag}")
                st.caption(s["desc"])
                st.code(json.dumps(fill_context(s["args"]) if s["status"] != "pending" else s["args"], indent=2), language="json")
                if s["result"]:
                    st.info(s["result"])
                if s["status"] == "awaiting":
                    st.warning("This action cannot be undone. Approve to execute?")
                    c1, c2 = st.columns(2)
                    if c1.button("✅ Approve", key=f"a{s['id']}", use_container_width=True):
                        log(f"Step {s['id']} approved by user")
                        run_step(s)
                        advance()
                        st.rerun()
                    if c2.button("🚫 Reject", key=f"r{s['id']}", use_container_width=True):
                        s["status"], s["result"] = "rejected", "Rejected by user - not executed."
                        log(f"Step {s['id']} rejected by user")
                        advance()
                        st.rerun()
        if all(s["status"] in ("done", "rejected", "error") for s in st.session_state.plan):
            st.success(summary())
    with right:
        st.subheader("🧾 Activity log")
        st.code("\n".join(st.session_state.log), language="text")
        if st.session_state.drafts:
            st.subheader("📝 Latest draft")
            d = st.session_state.drafts[-1]
            st.text(f"To: {d['to']}\nSubject: {d['subject']}\n\n{d['body']}")
else:
    st.info("Enter a goal in the chat box to start.")
