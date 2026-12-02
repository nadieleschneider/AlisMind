import json
import os
import re
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

from agent_core import AgentStore


BASE_DIR = Path(__file__).resolve().parent.parent
MEMORY_DIR = Path(os.getenv("OMNI_MEMORY_DIR", BASE_DIR / ".omni_memory"))
MEMORY_DIR.mkdir(parents=True, exist_ok=True)
AGENT_STORE = AgentStore(MEMORY_DIR / "omni_agent.sqlite3")


def configure_database(memory_dir):
    global MEMORY_DIR, AGENT_STORE

    memory_dir = Path(memory_dir)
    if memory_dir == MEMORY_DIR:
        return
    memory_dir.mkdir(parents=True, exist_ok=True)
    MEMORY_DIR = memory_dir
    AGENT_STORE.database_path = MEMORY_DIR / "omni_agent.sqlite3"
    AGENT_STORE.database_path.parent.mkdir(parents=True, exist_ok=True)
    AGENT_STORE._initialize()
    carregar_sessoes.clear()
    listar_relatorios_vagas.clear()


def session_file_path(session_id):
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
        raise ValueError("Identificador de conversa inválido.")
    return MEMORY_DIR / f"{session_id}.json"


def _normalize_chat_search_text(text):
    normalized = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return re.sub(r"\s+", " ", normalized).strip()


def salvar_json_atomic(caminho, dados):
    temporario = caminho.with_name(f".{caminho.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporario.open("w", encoding="utf-8") as arquivo:
            json.dump(dados, arquivo, ensure_ascii=False, indent=4)
        os.replace(temporario, caminho)
    finally:
        if temporario.exists():
            temporario.unlink()


@st.cache_data(ttl=30, max_entries=2)
def carregar_sessoes():
    sessoes = []
    for arquivo in MEMORY_DIR.iterdir():
        if arquivo.is_file() and arquivo.suffix == ".json" and not arquivo.name.startswith("vaga_"):
            try:
                with arquivo.open("r", encoding="utf-8") as f:
                    dados = json.load(f)
                if not isinstance(dados, dict):
                    AGENT_STORE.log_event(
                        "chat_history_invalid_format", f"filename={arquivo.name}"
                    )
                    continue
                session_id = dados.get("id", arquivo.stem)
                if not isinstance(session_id, str) or not re.fullmatch(
                    r"[A-Za-z0-9_-]{1,64}", session_id
                ):
                    session_id = arquivo.stem
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
                    continue
                titulo = dados.get("titulo", "Nova Conversa")
                data = dados.get("data", "")
                sessoes.append({
                    "id": session_id,
                    "titulo": titulo if isinstance(titulo, str) else "Nova Conversa",
                    "data": data if isinstance(data, str) else "",
                    "fixada": dados.get("fixada") is True,
                })
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                AGENT_STORE.log_event("chat_history_read_error", f"filename={arquivo.name}")
                continue
    sessoes.sort(
        key=lambda x: (x["fixada"], x["data"]),
        reverse=True,
    )
    return sessoes


def carregar_contexto_chats_anteriores(prompt, session_id, max_chars=6000):
    normalized_prompt = _normalize_chat_search_text(prompt)
    history_references = (
        "conversa anterior",
        "conversas anteriores",
        "chat anterior",
        "chats anteriores",
        "conversa passada",
        "conversas passadas",
        "conversa antiga",
        "conversas antigas",
        "historico de conversa",
        "historico de chat",
        "historico anterior",
        "olhe o historico",
        "veja o historico",
        "consulte o historico",
    )
    if not any(reference in normalized_prompt for reference in history_references):
        return ""
    if max_chars < 1:
        raise ValueError("O limite do contexto de chats anteriores precisa ser positivo.")

    ignored_terms = {
        "conversa",
        "conversas",
        "chat",
        "chats",
        "anterior",
        "anteriores",
        "passada",
        "passadas",
        "passado",
        "passados",
        "antiga",
        "antigas",
        "historico",
        "olhe",
        "olhar",
        "veja",
        "ver",
        "consulte",
        "pode",
        "poderia",
        "consegue",
        "sobre",
        "para",
        "por",
        "favor",
        "voce",
        "meu",
        "minha",
        "meus",
        "minhas",
        "falar",
        "falamos",
        "falando",
        "assunto",
    }
    terms = {
        term
        for term in re.findall(r"\w+", normalized_prompt)
        if len(term) > 3 and term not in ignored_terms
    }
    sessions = []
    for path in MEMORY_DIR.glob("*.json"):
        if path.name.startswith("vaga_"):
            continue
        try:
            if path.stat().st_size > 10_000_000:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        stored_session_id = payload.get("id", path.stem)
        if stored_session_id == session_id or path.stem == session_id:
            continue
        title = payload.get("titulo", "Conversa")
        messages = payload.get("mensagens", [])
        if not isinstance(title, str) or not isinstance(messages, list):
            continue
        valid_messages = [
            message
            for message in messages
            if isinstance(message, dict)
            and message.get("role") in {"user", "assistant"}
            and isinstance(message.get("content"), str)
        ]
        searchable_text = _normalize_chat_search_text(
            title
            + "\n"
            + "\n".join(message["content"] for message in valid_messages)
        )
        score = sum(searchable_text.count(term) for term in terms)
        if terms and not score:
            continue
        created_at = payload.get("data", "")
        sessions.append((
            score,
            created_at if isinstance(created_at, str) else "",
            title,
            valid_messages,
        ))

    sessions.sort(key=lambda item: (item[0], item[1]), reverse=True)
    sections = []
    remaining_chars = max_chars
    for _, created_at, title, messages in sessions[:2]:
        header = f"Conversa local anterior — {title} ({created_at}):\n"
        if len(header) >= remaining_chars:
            break
        section = [header]
        remaining_chars -= len(header)
        for message in messages[-6:]:
            content = message["content"].strip()
            if len(content) > 1600:
                content = content[:800] + "\n[... trecho omitido ...]\n" + content[-800:]
            entry = f"{message['role']}: {content}\n"
            if len(entry) > remaining_chars:
                entry = entry[:remaining_chars]
            section.append(entry)
            remaining_chars -= len(entry)
            if remaining_chars <= 0:
                break
        sections.append("".join(section))
        if remaining_chars <= 0:
            break
    return "\n".join(sections)


def carregar_mensagens(session_id):
    try:
        caminho = session_file_path(session_id)
    except ValueError:
        AGENT_STORE.log_event("invalid_session_id", "Conversa com identificador inválido.")
        return "Nova Conversa", []
    if caminho.exists():
        try:
            with caminho.open("r", encoding="utf-8") as f:
                dados = json.load(f)
            if not isinstance(dados, dict):
                AGENT_STORE.log_event("chat_invalid_format", f"filename={caminho.name}")
                return "Nova Conversa", []
            titulo = dados.get("titulo", "Conversa")
            mensagens = dados.get("mensagens", [])
            if not isinstance(titulo, str) or not isinstance(mensagens, list):
                AGENT_STORE.log_event("chat_invalid_fields", f"filename={caminho.name}")
                return "Nova Conversa", []
            mensagens_validas = [
                mensagem
                for mensagem in mensagens
                if isinstance(mensagem, dict)
                and isinstance(mensagem.get("role"), str)
                and mensagem.get("role") in {"user", "assistant"}
                and isinstance(mensagem.get("content"), str)
            ]
            return titulo, mensagens_validas
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            AGENT_STORE.log_event("chat_read_error", f"filename={caminho.name}")
            return "Nova Conversa", []
    return "Nova Conversa", []


def salvar_mensagens(session_id, titulo, mensagens):
    try:
        caminho = session_file_path(session_id)
    except ValueError as error:
        st.error(str(error))
        return
    dados = {
        "id": session_id,
        "titulo": titulo,
        "data": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mensagens": mensagens,
        "fixada": st.session_state.get("chat_pinned", False),
    }
    try:
        salvar_json_atomic(caminho, dados)
        carregar_sessoes.clear()
    except OSError:
        st.warning("Não foi possível salvar a conversa localmente.")


def atualizar_conversa_fixada(session_id, fixada):
    caminho = session_file_path(session_id)
    try:
        with caminho.open("r", encoding="utf-8") as arquivo:
            dados = json.load(arquivo)
        if not isinstance(dados, dict):
            raise ValueError("O arquivo da conversa tem um formato inválido.")
        dados["fixada"] = fixada
        salvar_json_atomic(caminho, dados)
        carregar_sessoes.clear()
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError(
            f"Não foi possível atualizar a conversa: {error}"
        ) from error


def apagar_conversa(session_id):
    try:
        session_file_path(session_id).unlink()
    except OSError as error:
        st.error(f"Não foi possível apagar a conversa: {error}")
        return

    carregar_sessoes.clear()
    AGENT_STORE.log_event("chat_deleted", f"session={session_id}")
    st.session_state.pending_chat_delete = None
    if st.session_state.session_id == session_id:
        sessoes_restantes = carregar_sessoes()
        if sessoes_restantes:
            novo_id = sessoes_restantes[0]["id"]
            st.session_state.session_id = novo_id
            (
                st.session_state.session_titulo,
                st.session_state.messages,
            ) = carregar_mensagens(novo_id)
            st.session_state.chat_pinned = sessoes_restantes[0]["fixada"]
        else:
            st.session_state.session_id = str(uuid.uuid4())[:8]
            st.session_state.session_titulo = "Nova Conversa"
            st.session_state.messages = []
            st.session_state.chat_pinned = False
    st.rerun()


def salvar_relatorio_vagas(categoria, conteudo):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_formatada = datetime.now().strftime("%d/%m/%Y às %H:%M")
    filename = f"vaga_{timestamp}.json"
    caminho = MEMORY_DIR / filename
    dados = {
        "id": timestamp,
        "categoria": categoria,
        "data": data_formatada,
        "conteudo": conteudo,
    }
    try:
        salvar_json_atomic(caminho, dados)
        listar_relatorios_vagas.clear()
    except OSError:
        st.warning("Não foi possível salvar o histórico de vagas.")


@st.cache_data(ttl=30, max_entries=2)
def listar_relatorios_vagas():
    relatorios = []
    for arquivo in MEMORY_DIR.iterdir():
        if arquivo.is_file() and arquivo.name.startswith("vaga_") and arquivo.suffix == ".json":
            try:
                with arquivo.open("r", encoding="utf-8") as f:
                    dados = json.load(f)
                if not isinstance(dados, dict):
                    AGENT_STORE.log_event(
                        "jobs_history_invalid_format", f"filename={arquivo.name}"
                    )
                    continue
                if not all(
                    isinstance(dados.get(campo), str)
                    for campo in ("id", "categoria", "data", "conteudo")
                ):
                    AGENT_STORE.log_event(
                        "jobs_history_invalid_fields", f"filename={arquivo.name}"
                    )
                    continue
                relatorios.append(dados)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                AGENT_STORE.log_event("jobs_history_read_error", f"filename={arquivo.name}")
                continue
    relatorios.sort(key=lambda x: x["id"], reverse=True)
    return relatorios
