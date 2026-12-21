"""チャット画面。このPCのブラウザからだけ開ける。

声の会話と同じAssistantを使うので、声で話した続きをここで打てる。
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from flask import Flask, abort, jsonify, redirect, render_template, request
from werkzeug.serving import make_server

from .assistant import Assistant
from .google import GoogleError
from .ollama_client import OllamaError
from .weekly import Review

KINDS = {"chosen", "same", "none", "unknown"}


def create_app(assistant: Assistant, review: Review) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    app.json.ensure_ascii = False
    persona, google = assistant.persona, review.google
    store = persona.store
    port = assistant.config.chat.port

    @app.before_request
    def only_this_pc() -> None:
        """ほかのサイトを開いているときに、そのサイトから記録を読まれたり送られたりするのを防ぐ。"""
        if request.host not in {f"localhost:{port}", f"127.0.0.1:{port}"}:
            abort(403)
        if request.method != "GET" and request.headers.get("X-Tetra") != "1":
            abort(403)

    @app.after_request
    def keep_private(response: Any) -> Any:
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["Referrer-Policy"] = "no-referrer"
        if not request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(OllamaError)
    @app.errorhandler(GoogleError)
    @app.errorhandler(ValueError)
    def explain(error: Exception) -> Any:
        return jsonify(error=str(error)), 400

    def body() -> dict[str, Any]:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    def card_or_404(card_id: int) -> dict[str, Any]:
        return store.card(card_id) or abort(404)

    @app.get("/")
    def page() -> str:
        return render_template("chat.html", name=assistant.config.assistant.name)

    @app.get("/api/state")
    def state() -> Any:
        return jsonify(
            turns=store.turns(request.args.get("after", 0, type=int)),
            cards=store.cards(),
            learning=assistant.learning > 0,
            reviewing=review.running,
            reviewed=store.get("reviewed"),
            google=google.services,
        )

    @app.post("/api/chat")
    def chat() -> Any:
        text = str(body().get("text") or "").strip()
        if not text:
            raise ValueError("メッセージを入れてください。")
        with assistant._talk:  # 答えの番号を、ほかの質問の番号と取り違えない
            assistant.turn_id = 0
            reply = assistant.ask(text[:2000], "chat")
            turn_id = assistant.turn_id
        if turn_id:
            assistant.learn_later(turn_id, text[:2000])
        return jsonify(reply=reply, saved=bool(turn_id))

    @app.post("/api/cards/<int:card_id>/answer")
    def answer(card_id: int) -> Any:
        card_or_404(card_id)
        data = body()
        kind, choices = data.get("kind"), data.get("choices") or []
        if kind not in KINDS or not isinstance(choices, list):
            raise ValueError("答えを選んでください。")
        return jsonify(persona.answer(card_id, kind, choices, str(data.get("note") or "")))

    @app.post("/api/cards/<int:card_id>/release")
    def release(card_id: int) -> Any:
        card_or_404(card_id)
        store.release_answer(card_id)
        return jsonify(store.card(card_id))

    @app.post("/api/cards/<int:card_id>/remake")
    def remake(card_id: int) -> Any:
        card_or_404(card_id)
        return jsonify(persona.remake(card_id))

    @app.post("/api/cards/<int:card_id>/suggest")
    def suggest(card_id: int) -> Any:
        card_or_404(card_id)
        return jsonify(persona.refresh_suggestions(card_id))

    @app.delete("/api/cards/<int:card_id>")
    def remove_card(card_id: int) -> Any:
        store.run("UPDATE cards SET removed=1 WHERE id=?", card_id)
        return jsonify(ok=True)

    @app.post("/api/suggestions/<int:suggestion_id>/pick")
    def pick(suggestion_id: int) -> Any:
        store.pick_suggestion(suggestion_id)
        return jsonify(ok=True)

    @app.get("/api/records")
    def records() -> Any:
        return jsonify(actions=store.records("action"), words=store.records("word"))

    @app.delete("/api/records/<int:record_id>")
    def remove_record(record_id: int) -> Any:
        store.remove_record(record_id)
        return jsonify(ok=True)

    @app.post("/api/review")
    def start_review() -> Any:
        return jsonify(review.run())

    @app.post("/api/google/connect")
    def connect() -> Any:
        data = body()
        services = data.get("services") if isinstance(data.get("services"), list) else []
        return jsonify(url=google.start(str(data.get("client") or ""), services, f"http://127.0.0.1:{port}/google"))

    @app.get("/google")
    def connected() -> Any:
        google.finish(request.args.get("state", ""), request.args.get("code", ""))
        return redirect("/")

    @app.delete("/api/google")
    def disconnect() -> Any:
        google.disconnect()
        return jsonify(ok=True)

    return app


def serve(assistant: Assistant, review: Review, stop: threading.Event) -> str:
    """裏でチャット画面を開き、URLを返す。"""
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # 画面は3秒ごとに読みに来るので、毎回は記録しない
    port = assistant.config.chat.port
    server = make_server("127.0.0.1", port, create_app(assistant, review), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=review.watch, args=(stop,), daemon=True).start()
    return f"http://localhost:{port}"
