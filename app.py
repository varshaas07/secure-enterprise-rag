"""
Multimodal PDF chatbot with RBAC: indexes text, tables and figures/charts
together, and enforces role-based access control as a hard filter at the
retrieval layer -- not a prompt instruction. The LLM never sees a chunk
whose department/access_level the logged-in user isn't cleared for.

Login is handled by Supabase Auth (email + password). Each employee's role
is stored in the `profiles` table in Supabase.

Department tagging is CONTENT-BASED, not upload-based: each chunk is
classified by what it actually talks about (keyword scoring, with an
optional LLM fallback for ambiguous chunks), so a single large document
covering multiple departments gets split correctly regardless of who
uploaded it.

Two extraction bugs are fixed in this version, both about chunk boundaries
leaking unrelated content into each other:
  1. pdfplumber's extract_text() linearizes table cells into the plain text
     stream with no guaranteed separator, so a table row could run directly
     into the next paragraph (e.g. "...35.7%Q4 FY26 (proj.)..."). Table
     regions are now excluded from text extraction (tables are already
     captured separately via extract_tables()), so this can't happen.
  2. Classification runs per PARAGRAPH before chunking, not on arbitrary
     1000-char windows -- so a short trailing note can't drag an unrelated
     paragraph's numbers into its own classification.

Setup:
    pip install streamlit pymupdf pdfplumber langchain-text-splitters \
                langchain-google-genai langchain-community faiss-cpu supabase

    Put your keys in .streamlit/secrets.toml:
        GOOGLE_API_KEY = "..."
        SUPABASE_URL = "https://xxxx.supabase.co"
        SUPABASE_ANON_KEY = "sb_publishable_..."   # or the legacy anon key

Run:
    streamlit run app.py

Logins are the employees you created in Supabase (Authentication -> Users),
e.g. alice@company.com. Never put the service_role / secret key in this app.
"""

import base64
import io
import os
import random
import re
import time

import fitz  # PyMuPDF
import pdfplumber
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import create_client

# --- config -----------------------------------------------------------------

GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY not found in st.secrets or environment.")
    st.stop()

SUPABASE_URL = st.secrets.get("SUPABASE_URL") or os.environ.get("SUPABASE_URL")
SUPABASE_ANON_KEY = st.secrets.get("SUPABASE_ANON_KEY") or os.environ.get("SUPABASE_ANON_KEY")
if not SUPABASE_URL or not SUPABASE_ANON_KEY:
    st.error("SUPABASE_URL / SUPABASE_ANON_KEY not found in st.secrets or environment.")
    st.stop()

VISION_MODEL = "gemini-3.6-flash"
CHAT_MODEL = "gemini-3.6-flash"
EMBED_MODEL = "models/gemini-embedding-001"
RENDER_DPI = 150
MAX_VISION_PAGES = 30
MIN_SECONDS_BETWEEN_VISION_CALLS = 13  # keeps us under free-tier 5/min cap

FIGURE_PROMPT = """You are reading one page of a PDF document.

Describe every chart, diagram, figure, flowchart or screenshot on this page in
detail, so that someone who cannot see the page could answer questions about it.

For each visual:
- Say what kind of visual it is and give its title or caption.
- For charts: name the axes and units, list the series, and read off the
  concrete data points or approximate values, plus the trend they show.
- For diagrams and flowcharts: list every box/node by its exact label and
  describe the arrows connecting them, in order.
- For tables rendered as images: transcribe them.
- Spell out any text inside the visual verbatim.

Do not describe page headers, footers, logos, or body paragraphs -- those are
extracted separately. If the page has no meaningful visual, reply with exactly:
NO_FIGURE"""

# --- RBAC config --------------------------------------------------------------

DEPARTMENTS = ["general", "finance", "hr", "marketing"]
ACCESS_LEVELS = ["standard", "exec"]  # "exec" is the higher/confidential tier

ROLE_PERMISSIONS = {
    "general":   {"departments": {"general"},                                 "sees_exec_tier": False},
    "finance":   {"departments": {"general", "finance"},                      "sees_exec_tier": False},
    "hr":        {"departments": {"general", "hr"},                           "sees_exec_tier": False},
    "marketing": {"departments": {"general", "marketing"},                    "sees_exec_tier": False},
    "exec":      {"departments": {"general", "finance", "hr", "marketing"},   "sees_exec_tier": True},
}


# --- Supabase login -----------------------------------------------------------

def login_with_supabase(email: str, password: str) -> dict | None:
    """Sign in via Supabase Auth, then read this user's role from `profiles`.

    A new client is created per login on purpose. Do NOT cache/share it with
    @st.cache_resource: the client holds the signed-in user's session token,
    and a shared one would leak sessions between users.
    """
    client = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
    try:
        res = client.auth.sign_in_with_password({"email": email, "password": password})
        profile = (
            client.table("profiles")
            .select("full_name, role")
            .eq("id", res.user.id)
            .single()
            .execute()
            .data
        )
        try:
            client.auth.sign_out()  # we only needed the session for this lookup
        except Exception:
            pass
    except Exception:
        return None

    if not profile or profile.get("role") not in ROLE_PERMISSIONS:
        return None  # no profile or unknown role -> deny

    return {
        "username": email,  # audit log uses this key
        "role": profile["role"],
        "name": profile["full_name"],
    }


def clear_user_session():
    """Wipe everything tied to the previous user (chat history, caches, audit)
    so the next person who signs in on this browser session sees nothing."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def require_login():
    if "user" not in st.session_state:
        st.session_state.user = None
    if st.session_state.user is not None:
        return

    st.title("🔒 Sign in")
    st.caption("Use your work email and password.")
    with st.form("login_form"):
        email = st.text_input("Work email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        if not email.strip() or not password:
            st.error("Please enter your email and password.")
        else:
            with st.spinner("Signing in..."):
                user = login_with_supabase(email.strip().lower(), password)
            if user:
                st.session_state.user = user
                st.rerun()
            else:
                st.error("Invalid credentials, or your account has no role assigned.")

    st.stop()


def render_user_badge():
    user = st.session_state.user
    with st.sidebar:
        st.markdown(f"**{user['name']}**")
        perms = ROLE_PERMISSIONS[user["role"]]
        st.caption(
            f"Role: `{user['role']}` -> departments: "
            + ", ".join(sorted(perms["departments"]))
            + (" (+ exec-tier)" if perms["sees_exec_tier"] else "")
        )
        if st.button("Sign out", key="signout"):
            clear_user_session()
            st.rerun()
        st.divider()


def make_rbac_filter(role: str):
    perms = ROLE_PERMISSIONS[role]
    allowed_depts = perms["departments"]
    sees_exec_tier = perms["sees_exec_tier"]

    def _filter(metadata: dict) -> bool:
        dept_ok = metadata.get("department") in allowed_depts
        level_ok = sees_exec_tier or metadata.get("access_level", "standard") != "exec"
        return dept_ok and level_ok

    return _filter


def rbac_retrieve(vector_store, query: str, role: str, k: int = 5, fetch_k: int = 20):
    filter_fn = make_rbac_filter(role)
    try:
        docs = vector_store.max_marginal_relevance_search(
            query, k=k, fetch_k=fetch_k, filter=filter_fn
        )
    except TypeError:
        raw = vector_store.max_marginal_relevance_search(query, k=fetch_k, fetch_k=fetch_k * 2)
        docs = [d for d in raw if filter_fn(d.metadata)][:k]

    docs = [d for d in docs if filter_fn(d.metadata)]
    return docs


# --- content-based department classification ---------------------------------
# Replaces "tag everything with the uploader's department" with "classify
# what each chunk actually talks about". Classification runs on whole
# PARAGRAPHS (see split_into_paragraphs), not arbitrary embedding-sized
# windows, so a short trailing note can't drag an unrelated paragraph's
# numbers along with it.

DEPARTMENT_KEYWORDS = {
    "finance": [
        "revenue", "expenses", "profit", "margin", "budget", "quarter", "fy2",
        "cost of goods", "cash flow", "invoice", "accounts payable",
        "accounts receivable", "capex", "opex", "p&l", "balance sheet",
    ],
    "hr": [
        "headcount", "payroll", "salary", "salaries", "attrition", "employee",
        "hiring", "recruiting", "performance review", "benefits", "onboarding",
        "time-to-fill", "compensation", "leave policy",
    ],
    "marketing": [
        "campaign", "leads generated", "cost per lead", "cost/lead",
        "conversion rate", "brand", "advertising", "ad spend", "webinar",
        "trade show", "marketing spend", "click-through",
    ],
}

CLASSIFY_PROMPT = """Classify which department this text belongs to.
Respond with exactly one word: finance, hr, marketing, or general.

Text:
{text}

Answer with one word only."""


def split_into_paragraphs(text: str) -> list[str]:
    """Blank-line-separated blocks. Each becomes its own classification
    unit, so unrelated content never gets merged into one department
    decision just because pdfplumber's linear extraction put them close
    together on the page."""
    blocks = re.split(r"\n\s*\n", text.strip())
    out = []
    for b in blocks:
        b = b.strip()
        if b:
            out.append(b)
    return out


def classify_department_keywords(text: str) -> str | None:
    """Fast, free, local. Returns None if genuinely ambiguous. Requires a
    clear win (>=3 hits, at least double the runner-up) so a couple of
    incidental word matches can't flip the classification."""
    lowered = text.lower()
    scores = {
        dept: sum(lowered.count(kw) for kw in kws)
        for dept, kws in DEPARTMENT_KEYWORDS.items()
    }
    if not any(scores.values()):
        return None
    best_dept = max(scores, key=scores.get)
    best_score = scores[best_dept]
    sorted_scores = sorted(scores.values(), reverse=True)
    runner_up = sorted_scores[1] if len(sorted_scores) > 1 else 0
    if best_score >= 3 and best_score >= runner_up * 2:
        return best_dept
    return None


def classify_department_llm(llm, text: str) -> str:
    """Slow, costs a call -- only used when the keyword pass is ambiguous
    and use_llm_fallback is enabled."""
    try:
        raw = llm.invoke([HumanMessage(content=CLASSIFY_PROMPT.format(text=text[:800]))]).content
        result = (raw if isinstance(raw, str) else str(raw)).strip().lower()
        for dept in ["finance", "hr", "marketing", "general"]:
            if dept in result:
                return dept
    except Exception:
        pass
    return "general"  # safe, least-privileged default


def classify_department(text: str, uploader_department: str, llm=None,
                         use_llm_fallback: bool = False) -> str:
    """Precedence: keyword match > LLM fallback (if enabled) > uploader's
    own department as a floor (not an override) > "general"."""
    dept = classify_department_keywords(text)
    if dept:
        return dept
    if use_llm_fallback and llm is not None:
        dept = classify_department_llm(llm, text)
        if dept != "general":
            return dept
    return uploader_department if uploader_department != "general" else "general"


def extract_text_excluding_tables(plumber_page) -> str:
    """Plain body text ONLY -- table cells are excluded so they can never
    bleed into a neighboring paragraph with no separator (e.g. a row like
    '...35.7%' running straight into the next row/paragraph as one
    string). Tables are captured separately via extract_tables()."""
    try:
        tables = plumber_page.find_tables()
    except Exception:
        tables = []

    if not tables:
        return (plumber_page.extract_text() or "").strip()

    table_bboxes = [t.bbox for t in tables]

    def _is_in_bbox(obj, bbox):
        x0, top, x1, bottom = bbox
        v_mid = (obj["top"] + obj["bottom"]) / 2
        h_mid = (obj["x0"] + obj["x1"]) / 2
        return x0 <= h_mid < x1 and top <= v_mid < bottom

    def _outside_all_tables(obj):
        return not any(_is_in_bbox(obj, bbox) for bbox in table_bboxes)

    filtered_page = plumber_page.filter(_outside_all_tables)
    return (filtered_page.extract_text() or "").strip()


# --- extraction -------------------------------------------------------------

def page_has_visuals(page: "fitz.Page") -> bool:
    if page.get_images(full=True):
        return True
    return len(page.get_drawings()) >= 8


def render_page_png(page: "fitz.Page", dpi: int = RENDER_DPI) -> bytes:
    return page.get_pixmap(dpi=dpi).tobytes("png")


def tables_to_markdown(plumber_page) -> list[str]:
    out = []
    for table in plumber_page.extract_tables():
        rows = [
            [(cell or "").replace("\n", " ").strip() for cell in row]
            for row in table
            if any(cell for cell in row)
        ]
        if len(rows) < 2:
            continue
        header, *body = rows
        width = max(len(r) for r in rows)
        pad = lambda r: r + [""] * (width - len(r))  # noqa: E731
        md = ["| " + " | ".join(pad(header)) + " |",
              "| " + " | ".join(["---"] * width) + " |"]
        md += ["| " + " | ".join(pad(r)) + " |" for r in body]
        out.append("\n".join(md))
    return out


_last_vision_call_time = {"t": 0.0}


def describe_figures(vision_llm, png_bytes: bytes, max_retries: int = 4):
    b64 = base64.b64encode(png_bytes).decode()
    message = HumanMessage(content=[
        {"type": "text", "text": FIGURE_PROMPT},
        {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"},
    ])

    elapsed = time.time() - _last_vision_call_time["t"]
    if elapsed < MIN_SECONDS_BETWEEN_VISION_CALLS:
        time.sleep(MIN_SECONDS_BETWEEN_VISION_CALLS - elapsed)

    raw = None
    for attempt in range(max_retries):
        try:
            raw = vision_llm.invoke([message]).content
            _last_vision_call_time["t"] = time.time()
            break
        except Exception as exc:
            msg = str(exc)
            transient = "RESOURCE_EXHAUSTED" in msg or "429" in msg or "UNAVAILABLE" in msg or "503" in msg
            _last_vision_call_time["t"] = time.time()
            if transient and attempt < max_retries - 1:
                wait = 10 * (attempt + 1) + random.uniform(0, 3)
                st.warning(f"Model busy/rate-limited, retrying in {wait:.0f}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
                continue
            st.warning(f"Vision call failed on a page: {exc}")
            return None
    if raw is None:
        return None

    if isinstance(raw, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in raw
        ).strip()
    else:
        text = (raw or "").strip()

    if not text or "NO_FIGURE" in text[:40].upper():
        return None
    return text


@st.cache_resource(show_spinner=False)
def build_vector_store(cache_key: str, file_bytes: bytes, use_vision: bool,
                        uploader_department: str, access_level: str,
                        use_llm_dept_fallback: bool = False):
    """Builds the FAISS index. Every chunk -- text, table, and figure alike --
    is tagged with a department detected from ITS OWN CONTENT, classified
    per-paragraph (for text) or per-table/per-figure-description, not
    blindly stamped with the uploader's department."""
    vision_llm = ChatGoogleGenerativeAI(
        model=VISION_MODEL,
        temperature=0.0,
        max_output_tokens=2000,
        google_api_key=GOOGLE_API_KEY,
    )

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200,
    )

    docs: list[Document] = []
    stats = {"text": 0, "table": 0, "figure": 0}
    dept_counts = {d: 0 for d in DEPARTMENTS}
    vision_budget = MAX_VISION_PAGES

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    progress = st.progress(0.0, text="Reading PDF...")

    with pdfplumber.open(io.BytesIO(file_bytes)) as plumber_pdf:
        for i, page in enumerate(doc):
            page_no = i + 1
            plumber_page = plumber_pdf.pages[i]

            # 1. text -- table cells excluded, classified per PARAGRAPH,
            #    then sub-chunked (sub-chunks inherit the paragraph's dept
            #    so a smaller fragment never loses its surrounding context).
            body_text = extract_text_excluding_tables(plumber_page)
            for paragraph in split_into_paragraphs(body_text):
                dept = classify_department(
                    paragraph, uploader_department, llm=vision_llm,
                    use_llm_fallback=use_llm_dept_fallback,
                )
                dept_counts[dept] += 1
                for chunk in splitter.split_text(paragraph):
                    docs.append(Document(
                        page_content=f"[Page {page_no} | text]\n{chunk}",
                        metadata={"department": dept, "access_level": access_level,
                                  "page": page_no, "type": "text"},
                    ))
                    stats["text"] += 1

            # 2. tables -- classified per table, using the table's own
            #    header + content (already isolated from surrounding text).
            for md in tables_to_markdown(plumber_page):
                dept = classify_department(
                    md, uploader_department, llm=vision_llm,
                    use_llm_fallback=use_llm_dept_fallback,
                )
                dept_counts[dept] += 1
                docs.append(Document(
                    page_content=f"[Page {page_no} | table]\n{md}",
                    metadata={"department": dept, "access_level": access_level,
                              "page": page_no, "type": "table"},
                ))
                stats["table"] += 1

            # 3. figures -- classified per paragraph of the generated
            #    description, same reasoning as body text above.
            if use_vision and vision_budget > 0 and page_has_visuals(page):
                progress.progress(i / len(doc), text=f"Looking at figures on page {page_no}...")
                description = describe_figures(vision_llm, render_page_png(page))
                vision_budget -= 1
                if description:
                    for paragraph in split_into_paragraphs(description):
                        dept = classify_department(
                            paragraph, uploader_department, llm=vision_llm,
                            use_llm_fallback=use_llm_dept_fallback,
                        )
                        dept_counts[dept] += 1
                        for chunk in splitter.split_text(paragraph):
                            docs.append(Document(
                                page_content=f"[Page {page_no} | figure]\n{chunk}",
                                metadata={"department": dept, "access_level": access_level,
                                          "page": page_no, "type": "figure"},
                            ))
                            stats["figure"] += 1

            progress.progress((i + 1) / len(doc), text=f"Indexed page {page_no}/{len(doc)}")

    doc.close()
    progress.empty()

    if not docs:
        raise ValueError("No readable content found in this PDF.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL, google_api_key=GOOGLE_API_KEY
    )
    return FAISS.from_documents(docs, embeddings), stats, dept_counts


# --- chat helpers -------------------------------------------------------------

def normalize_question(q: str) -> str:
    q = q.strip().lower()
    q = "".join(ch for ch in q if ch.isalnum() or ch.isspace())
    return " ".join(q.split())


def format_docs(docs) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)


def format_history(messages_key: str) -> str:
    msgs = st.session_state.get(messages_key, [])
    if not msgs:
        return "None"
    return "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in msgs[-6:]
    )


def run_chatbot_ui(messages_key: str, uploader_label: str, header: str, caption: str,
                    department: str, allow_exec_tagging: bool = False):
    """`department` here is the UPLOADER's department -- used only as a floor
    for ambiguous paragraphs, not a blanket tag. Real tagging happens inside
    build_vector_store via per-paragraph content classification."""
    user = st.session_state.user
    st.header(header)
    st.caption(caption)

    if messages_key not in st.session_state:
        st.session_state[messages_key] = []
    if "rbac_audit" not in st.session_state:
        st.session_state.rbac_audit = []
    cache_state_key = f"{messages_key}_qa_cache"
    if cache_state_key not in st.session_state:
        st.session_state[cache_state_key] = {}

    with st.sidebar:
        render_user_badge()
        st.title("Your Documents")
        file = st.file_uploader(uploader_label, type="pdf", key=f"{messages_key}_uploader")
        use_vision = st.toggle(
            "Read charts and diagrams", value=True,
            help="Renders pages containing visuals and describes them with the "
                 "vision model. Slower and costs extra tokens.",
            key=f"{messages_key}_vision_toggle",
        )
        use_llm_dept_fallback = st.toggle(
            "Use AI for ambiguous department detection", value=False,
            help="When a paragraph's department can't be determined by "
                 "keywords alone, ask the LLM to classify it (extra API "
                 "calls). If off, ambiguous paragraphs default to your own "
                 "department, or 'general' if none is set.",
            key=f"{messages_key}_llm_dept_toggle",
        )
        access_level = "standard"
        if allow_exec_tagging:
            mark_exec = st.checkbox(
                "Mark this document Executive-only",
                key=f"{messages_key}_exec_toggle",
                help="Only users with the 'exec' role will be able to retrieve "
                     "from this document, regardless of department.",
            )
            access_level = "exec" if mark_exec else "standard"
        if st.button("← Back to home", key=f"{messages_key}_back"):
            st.session_state.page = None
            st.rerun()

    if file is None:
        return

    cache_key = f"{file.name}-{file.size}-{department}-{access_level}-{use_vision}-{use_llm_dept_fallback}-v2"
    if st.session_state.get(f"{messages_key}_active_file") != cache_key:
        st.session_state[cache_state_key] = {}
        st.session_state[f"{messages_key}_active_file"] = cache_key
    vector_store, stats, dept_counts = build_vector_store(
        cache_key, file.getvalue(), use_vision, department, access_level, use_llm_dept_fallback
    )
    with st.sidebar:
        st.success(
            f"Indexed {stats['text']} text chunks, "
            f"{stats['table']} tables, {stats['figure']} figure chunks."
        )
        breakdown = ", ".join(f"{d}={c}" for d, c in dept_counts.items() if c)
        st.caption(f"Detected department breakdown: {breakdown or 'none'}")

    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0.3,
        max_output_tokens=1000,
        google_api_key=GOOGLE_API_KEY,
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "The context below is a mix of three kinds of excerpts, each tagged with "
         "its page number and type:\n"
         "- [text]   : body text copied from the page\n"
         "- [table]  : a table converted to markdown\n"
         "- [figure] : a written description of a chart, diagram or image, "
         "produced by a vision model reading that page\n\n"
         "Guidelines:\n"
         "1. Answer using only the context below -- no outside knowledge.\n"
         "2. Include relevant details, numbers and explanations.\n"
         "3. When you use a [figure] excerpt, say which figure or diagram it "
         "came from, and cite the page number.\n"
         "4. Treat figure descriptions as a secondhand reading of the visual: if "
         "a value looks approximate, say so.\n"
         "5. Use bullets for long lists.\n"
         "6. If the answer is not in the context, say so politely.\n\n"
         "Context:\n{context}\n\n"
         "Conversation so far:\n{history}"),
        ("human", "{question}"),
    ])

    for msg in st.session_state[messages_key]:
        st.chat_message(msg["role"]).write(msg["content"])

    user_question = st.chat_input("Ask a question about your PDF...", key=f"{messages_key}_input")

    if user_question:
        st.chat_message("user").write(user_question)
        st.session_state[messages_key].append({"role": "user", "content": user_question})

        history_snapshot = format_history(messages_key)

        norm_q = normalize_question(user_question)
        cache = st.session_state[cache_state_key]
        cache_hit = cache.get(norm_q)

        if cache_hit is not None:
            retrieved = cache_hit["retrieved"]
            response = cache_hit["answer"]
            with st.chat_message("assistant"):
                st.write(response)
                st.caption("⚡ Answered from this chat's cache (repeat question).")
                if retrieved:
                    with st.expander("Sources used (post-RBAC-filter)"):
                        for d in retrieved:
                            st.markdown(
                                f"**Page {d.metadata['page']} · {d.metadata['type']} · "
                                f"dept={d.metadata['department']} · level={d.metadata['access_level']}**"
                            )
                            st.text(d.page_content[:600])
            st.session_state.rbac_audit.append({
                "user": user["username"], "role": user["role"],
                "question": user_question, "chunks_returned": len(retrieved),
                "cache_hit": True,
            })
            st.session_state[messages_key].append({"role": "assistant", "content": response})
            return

        retrieved = rbac_retrieve(vector_store, user_question, user["role"], k=5, fetch_k=20)
        st.session_state.rbac_audit.append({
            "user": user["username"], "role": user["role"],
            "question": user_question, "chunks_returned": len(retrieved),
            "cache_hit": False,
        })

        if not retrieved:
            response = (
                "I couldn't find anything you're cleared to see that answers this "
                "in the indexed document(s). This may be because the relevant "
                "content belongs to a department or access tier your role doesn't "
                "have access to."
            )
            with st.chat_message("assistant"):
                st.write(response)
        else:
            chain = (
                {
                    "context": lambda _: format_docs(retrieved),
                    "question": RunnablePassthrough(),
                    "history": lambda _: history_snapshot,
                }
                | prompt
                | llm
                | StrOutputParser()
            )
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = chain.invoke(user_question)
                st.write(response)
                with st.expander("Sources used (post-RBAC-filter)"):
                    for d in retrieved:
                        st.markdown(
                            f"**Page {d.metadata['page']} · {d.metadata['type']} · "
                            f"dept={d.metadata['department']} · level={d.metadata['access_level']}**"
                        )
                        st.text(d.page_content[:600])

        st.session_state[messages_key].append({"role": "assistant", "content": response})
        st.session_state[cache_state_key][norm_q] = {"answer": response, "retrieved": retrieved}

    with st.sidebar:
        with st.expander("RBAC audit trail (demo)"):
            for entry in st.session_state.rbac_audit[-10:]:
                tag = " (cached)" if entry.get("cache_hit") else ""
                st.caption(
                    f"{entry['user']} [{entry['role']}] -> \"{entry['question'][:40]}\" "
                    f"-> {entry['chunks_returned']} chunk(s) returned{tag}"
                )


# --- landing page -------------------------------------------------------------

def render_landing():
    render_user_badge()
    st.header("Choose a Chatbot")
    st.write("")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("General Chatbot")
        st.write("Open to any employee. Documents here default to `department=general`, "
                 "but any finance/HR/marketing content inside is still auto-detected "
                 "and access-restricted accordingly.")
        if st.button("Open General Chatbot", use_container_width=True):
            st.session_state.page = "existing"
            st.rerun()

    with col2:
        st.subheader("Dept Chatbot")
        st.write("Scoped to your department, enforced by role -- not a dropdown you can override.")
        if st.button("Open Dept Chatbot", use_container_width=True):
            st.session_state.page = "dept"
            st.rerun()


def render_dept_chatbot():
    user = st.session_state.user
    role = user["role"]

    if role == "general":
        render_user_badge()
        st.header("Dept Chatbot")
        st.warning(
            "Your role (`general`) isn't tied to a specific department. "
            "Use the General Chatbot instead -- it covers company-wide documents."
        )
        if st.button("← Back to home"):
            st.session_state.page = None
            st.rerun()
        return

    if role == "exec":
        with st.sidebar:
            render_user_badge()
        dept = st.selectbox(
            "Select department to view/upload for",
            [d for d in DEPARTMENTS if d != "general"],
        )
    else:
        dept = role

    st.info(
        f"You are viewing the **{dept}** chatbot. Uploaded content is classified "
        f"per-paragraph by what it actually talks about -- your role (`{dept}`) is only "
        f"used as a fallback for genuinely ambiguous text, not a blanket tag."
    )
    run_chatbot_ui(
        messages_key=f"dept_messages_{dept}",
        uploader_label="Upload a PDF (any size/scope) and start asking questions",
        header=f"{dept.capitalize()} Chatbot",
        caption=f"Reads text, tables and diagrams. Content is auto-classified by "
                f"department; only chunks matching `{dept}` (or `general`) are retrievable here.",
        department=dept,
        allow_exec_tagging=(role == "exec"),
    )


# --- router -------------------------------------------------------------

st.set_page_config(page_title="Multimodal Chatbot (RBAC)", page_icon="📄")

require_login()

if "page" not in st.session_state:
    st.session_state.page = None

if st.session_state.page is None:
    render_landing()
elif st.session_state.page == "existing":
    run_chatbot_ui(
        messages_key="messages",
        uploader_label="Upload a PDF and start asking questions",
        header="General Chatbot",
        caption="Reads text, tables and diagrams. Content is auto-classified by "
                "department at index time; department-specific content is still "
                "protected even though this page is open to everyone.",
        department="general",
        allow_exec_tagging=(st.session_state.user["role"] == "exec"),
    )
elif st.session_state.page == "dept":
    render_dept_chatbot()