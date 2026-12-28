"""Streamlit interface for the complete blog-writing graph."""

import base64
import re

import streamlit as st

from graph import build_blog_graph


@st.cache_resource
def get_graph():
    return build_blog_graph()


def render_blog_markdown(markdown: str) -> None:
    image_pattern = re.compile(
        r"!\[([^\]]*)\]\(data:image/png;base64,([A-Za-z0-9+/=]+)\)"
    )
    cursor = 0
    for match in image_pattern.finditer(markdown):
        st.markdown(markdown[cursor : match.start()])
        st.image(base64.b64decode(match.group(2)), caption=match.group(1))
        cursor = match.end()
    st.markdown(markdown[cursor:])


def main() -> None:
    st.set_page_config(page_title="Blog Writing Agent", page_icon="✍️", layout="wide")
    st.title("Blog Writing Agent")
    st.caption("Plan first, research when useful, then draft sections in parallel.")

    with st.form("blog_request"):
        topic = st.text_input("Blog topic", placeholder="How vector search works")
        audience = st.text_input("Audience", value="Curious beginners")
        tone = st.text_input("Tone", value="Clear and friendly")
        research_mode = st.selectbox(
            "Research mode",
            ["auto", "closed_book", "hybrid", "open_book"],
            format_func=lambda value: {
                "auto": "Automatic",
                "closed_book": "No web research",
                "hybrid": "Hybrid (router decides)",
                "open_book": "Always research",
            }[value],
        )
        submitted = st.form_submit_button("Write blog", type="primary")

    if submitted:
        if not topic.strip():
            st.error("Enter a topic before starting.")
            return
        status = st.status("Starting the blog workflow...", expanded=True)
        progress = st.empty()
        latest_state = {}
        try:
            for snapshot in get_graph().stream(
                {
                    "topic": topic.strip(),
                    "audience": audience.strip() or "general readers",
                    "tone": tone.strip() or "clear and helpful",
                    "research_mode": research_mode,
                },
                stream_mode="values",
            ):
                latest_state = snapshot
                events = snapshot.get("events", [])
                progress.write(events[-1] if events else "Preparing the next stage...")
            status.update(label="Blog draft complete", state="complete")
        except Exception as error:
            status.update(label="Blog workflow failed", state="error")
            st.exception(error)
            return

        for warning in latest_state.get("research_warnings", []):
            st.warning(warning)
        st.subheader("Markdown preview")
        render_blog_markdown(latest_state["markdown"])
        st.download_button(
            "Download Markdown",
            data=latest_state["markdown"],
            file_name="blog-draft.md",
            mime="text/markdown",
        )


if __name__ == "__main__":
    main()
