import hashlib
import os
import subprocess
import uuid
from pathlib import Path

import requests
import streamlit as st

from agent_core import search_web_tavily
from agent_executor import (
    parse_autonomy_plan,
    resolve_project_file,
    run_project_check,
    write_project_file,
)
from data.database import AGENT_STORE
from services.omni_service import call_omni


AUTONOMY_CAPABILITIES = {
    "search_documents": "Pesquisar nos documentos locais indexados",
    "web_search": "Pesquisar na web (consulta exige confirmação)",
    "create_tasks": "Criar tarefas locais",
    "update_task": "Atualizar tarefas locais",
    "draft_text": "Redigir textos, relatórios e rascunhos",
    "write_file": "Criar arquivos no projeto (substituições exigem confirmação)",
    "run_checks": "Executar verificações, testes e build (build exige confirmação)",
}


def _get_secret(name):
    try:
        return st.secrets.get(name)
    except FileNotFoundError:
        return None


def format_autonomy_capability(action):
    if not isinstance(action, str):
        return str(action)
    return AUTONOMY_CAPABILITIES.get(action, action)


def resolve_autonomy_project_root(path_value):
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError("Selecione uma pasta de projeto.")
    project_root = Path(path_value).expanduser().resolve()
    if not project_root.is_dir():
        raise ValueError("A pasta de projeto informada não existe ou não é uma pasta.")
    return project_root


def build_autonomy_plan_prompt(goal, enabled_capabilities, project_root):
    capability_descriptions = "\n".join(
        f"- {action}: {AUTONOMY_CAPABILITIES[action]}"
        for action in sorted(enabled_capabilities)
    )
    available_checks = ["syntax", "unit_tests"]
    if (project_root / "omni.spec").is_file():
        available_checks.append("build_exe")
    check_options = " | ".join(f'"{check}"' for check in available_checks)
    return f"""
Você é o planejador de tarefas do AlisMind. Transforme o pedido do usuário em
uma sequência pequena de ações concretas e use SOMENTE as ações autorizadas
abaixo. Não afirme que uma ação foi executada. Não invente ferramentas, vagas,
fontes, resultados ou capacidades.

Ações autorizadas:
{capability_descriptions}

Formato obrigatório: retorne somente um objeto JSON com uma chave "steps".
Cada etapa deve ter exatamente "action", "title" e "params".
Formato de parâmetros permitido:
- search_documents: {{"query": "texto"}}
- web_search: {{"query": "texto"}}
- create_tasks: {{"titles": ["etapa 1", "etapa 2"]}}
- update_task: {{"title": "título exato da tarefa", "status": "Pendente" | "Em andamento" | "Concluída"}}
- draft_text: {{"prompt": "instrução para redigir"}}
- write_file: {{"path": "caminho/relativo/ao/projeto.md", "content": "conteúdo"}}
- run_checks: {{"check": {check_options}}}

Use de 1 a 12 etapas. Não inclua comandos shell, código para executar, exclusão
de arquivos, envio de mensagens, candidaturas, publicações, compras, acesso a
contas ou mudanças fora do projeto. Para alterar um arquivo já existente, use
write_file: AlisMind pedirá confirmação separada antes de substituir.
Só escolha verificações existentes na pasta de projeto autorizada. Para
pesquisar na web, AlisMind pedirá confirmação separada para enviar cada
consulta ao Tavily. Para build_exe, AlisMind pedirá confirmação porque a pasta
de saída pode ser substituída. Não escolha build_exe se o usuário não pediu
explicitamente para gerar o executável.

Pedido do usuário:
{goal.strip()}
"""


def autonomy_approval(step, project_root):
    action = step["action"]
    params = step["params"]
    if action == "web_search":
        return {
            "reason": "A consulta abaixo será enviada ao provedor externo Tavily.",
            "fingerprint": None,
        }
    if action == "write_file":
        target = resolve_project_file(project_root, params["path"])
        if target.exists() and target.is_dir():
            raise ValueError("O caminho planejado aponta para uma pasta, não um arquivo.")
        if target.exists():
            file_bytes = target.read_bytes()
            if len(file_bytes) > 100_000:
                raise ValueError(
                    "O arquivo existente excede o limite de revisão de 100.000 bytes."
                )
            file_bytes.decode("utf-8")
            return {
                "reason": (
                    f"O arquivo {target.relative_to(project_root)} já existe. "
                    "Confirme se autoriza substituir seu conteúdo."
                ),
                "fingerprint": hashlib.sha256(file_bytes).hexdigest(),
            }
    if action == "run_checks" and params["check"] == "build_exe":
        return {
            "reason": (
                "O build pode substituir os artefatos existentes em dist\\AlisMind "
                "e build\\alismind. Confirme se autoriza essa alteração."
            ),
            "fingerprint": None,
        }
    return None


def execute_autonomy_step(
    step,
    model_name,
    project_root,
    overwrite_approved=False,
    approved_fingerprint=None,
):
    action = step["action"]
    params = step["params"]

    if action == "search_documents":
        documents = AGENT_STORE.search_documents(params["query"], limit=3)
        return [
            {
                "filename": document["filename"],
                "content": document["content"][:3000],
            }
            for document in documents
        ]
    if action == "web_search":
        search_api_key = (
            os.getenv("TAVILY_API_KEY")
            or os.getenv("OMNI_SEARCH_API_KEY")
            or _get_secret("TAVILY_API_KEY")
            or _get_secret("OMNI_SEARCH_API_KEY")
        )
        return search_web_tavily(params["query"], search_api_key, max_results=5)
    if action == "create_tasks":
        AGENT_STORE.add_tasks(params["titles"])
        return f"{len(params['titles'])} tarefa(s) adicionada(s) à lista local."
    if action == "update_task":
        matching_tasks = [
            task
            for task in AGENT_STORE.list_tasks()
            if task["title"].casefold() == params["title"].casefold()
        ]
        if len(matching_tasks) != 1:
            raise ValueError(
                "A atualização exige um único título de tarefa correspondente; "
                f"foram encontrados {len(matching_tasks)}."
            )
        AGENT_STORE.update_task_status(
            matching_tasks[0]["id"],
            params["status"],
        )
        return f"Tarefa atualizada para: {params['status']}."
    if action == "draft_text":
        draft = call_omni(
            [{"role": "user", "content": params["prompt"]}],
            model_name=model_name,
            temperature=0.4,
            max_tokens=4096,
        )
        if draft.startswith("⚠️"):
            raise ValueError(draft)
        return draft
    if action == "write_file":
        target = write_project_file(
            project_root,
            params["path"],
            params["content"],
            overwrite=overwrite_approved,
            expected_existing_hash=approved_fingerprint,
        )
        return {
            "path": str(target.relative_to(project_root)),
            "characters": len(params["content"]),
        }
    if action == "run_checks":
        return run_project_check(project_root, params["check"])
    raise ValueError(f"Ação autônoma não permitida: {action}")


def advance_autonomy_job(model_name):
    job = st.session_state.get("autonomous_job")
    if not job or job["status"] != "running":
        return

    project_root = Path(job["project_root"])
    while job["next_step"] < len(job["steps"]):
        index = job["next_step"]
        step = job["steps"][index]
        try:
            job["current_step_started"] = index
            AGENT_STORE.save_autonomy_job(job)
            approval = autonomy_approval(step, project_root)
            approved_step = next(
                (
                    approved
                    for approved in job["approved_steps"]
                    if approved["step_index"] == index
                ),
                None,
            )
            if approval and (
                approved_step is None
                or approved_step["fingerprint"] != approval["fingerprint"]
            ):
                job["pending_approval"] = {
                    "step_index": index,
                    "reason": approval["reason"],
                    "fingerprint": approval["fingerprint"],
                }
                job["status"] = "awaiting_approval"
                AGENT_STORE.save_autonomy_job(job)
                return

            AGENT_STORE.log_event(
                "autonomy_step_started",
                f"job={job['id']}; step={index + 1}; action={step['action']}",
            )
            result = execute_autonomy_step(
                step,
                model_name,
                project_root,
                overwrite_approved=approved_step is not None,
                approved_fingerprint=(
                    approved_step["fingerprint"] if approved_step else None
                ),
            )
            if step["action"] == "web_search":
                AGENT_STORE.add_consulted_sources(
                    step["params"]["query"],
                    result,
                )
        except (
            OSError,
            ValueError,
            requests.exceptions.RequestException,
            subprocess.TimeoutExpired,
        ) as error:
            job["status"] = "failed"
            job["error"] = str(error)
            job["current_step_started"] = None
            AGENT_STORE.save_autonomy_job(job)
            AGENT_STORE.log_event(
                "autonomy_step_failed",
                f"job={job['id']}; step={index + 1}; action={step['action']}; "
                f"error={type(error).__name__}",
            )
            return

        job["results"].append(
            {
                "title": step["title"],
                "action": step["action"],
                "result": result,
            }
        )
        job["next_step"] += 1
        job["current_step_started"] = None
        job["pending_approval"] = None
        AGENT_STORE.save_autonomy_job(job)
        AGENT_STORE.log_event(
            "autonomy_step_completed",
            f"job={job['id']}; step={index + 1}; action={step['action']}",
        )

    job["status"] = "completed"
    job["current_step_started"] = None
    AGENT_STORE.save_autonomy_job(job)
    AGENT_STORE.log_event(
        "autonomy_job_completed",
        f"job={job['id']}; steps={len(job['steps'])}",
    )


def start_autonomy_job(goal, enabled_capabilities, project_root_value, model_name):
    if not goal.strip():
        return "Descreva o pedido antes de autorizar a execução."
    if any(
        not isinstance(action, str) or action not in AUTONOMY_CAPABILITIES
        for action in enabled_capabilities
    ):
        return "A lista de ações permitidas contém uma opção inválida."

    try:
        project_root = resolve_autonomy_project_root(project_root_value)
    except ValueError as error:
        return str(error)

    response = call_omni(
        [
            {
                "role": "user",
                "content": build_autonomy_plan_prompt(
                    goal,
                    enabled_capabilities,
                    project_root,
                ),
            }
        ],
        model_name=model_name,
        temperature=0.1,
        max_tokens=3000,
    )
    if response.startswith("⚠️"):
        return response
    try:
        steps = parse_autonomy_plan(response)
    except ValueError as error:
        return f"Não foi possível iniciar a tarefa: {error}"

    unauthorized_actions = sorted(
        {
            step["action"]
            for step in steps
            if step["action"] not in enabled_capabilities
        }
    )
    if unauthorized_actions:
        return (
            "O plano propôs ações que você não autorizou: "
            + ", ".join(unauthorized_actions)
            + ". Nenhuma etapa foi executada."
        )
    if any(
        step["action"] == "run_checks"
        and step["params"]["check"] == "build_exe"
        and not (project_root / "omni.spec").is_file()
        for step in steps
    ):
        return (
            "O plano solicitou um build, mas a pasta autorizada "
            "não contém omni.spec. Nenhuma etapa foi executada."
        )

    job_id = uuid.uuid4().hex[:12]
    st.session_state.autonomous_job = {
        "id": job_id,
        "goal": goal.strip(),
        "project_root": str(project_root),
        "steps": steps,
        "next_step": 0,
        "results": [],
        "approved_steps": [],
        "pending_approval": None,
        "status": "running",
        "error": "",
        "current_step_started": None,
    }
    AGENT_STORE.save_autonomy_job(st.session_state.autonomous_job)
    AGENT_STORE.log_event(
        "autonomy_job_started",
        f"job={job_id}; steps={len(steps)}",
    )
    return None


def restore_autonomy_job():
    try:
        return AGENT_STORE.load_autonomy_job(), None
    except ValueError as error:
        return None, f"Não foi possível recuperar a tarefa autônoma: {error}"


def resume_autonomy_job():
    job = st.session_state.autonomous_job
    job["status"] = "running"
    job["interrupted_step"] = None
    job["current_step_started"] = None
    AGENT_STORE.save_autonomy_job(job)


def approve_autonomy_action():
    job = st.session_state.autonomous_job
    pending = job["pending_approval"]
    step_index = pending["step_index"]
    job["approved_steps"].append(
        {
            "step_index": step_index,
            "fingerprint": pending["fingerprint"],
        }
    )
    job["pending_approval"] = None
    job["status"] = "running"
    AGENT_STORE.save_autonomy_job(job)
    AGENT_STORE.log_event(
        "autonomy_action_approved",
        f"job={job['id']}; step={step_index + 1}",
    )


def invalidate_autonomy_approval():
    job = st.session_state.autonomous_job
    job["pending_approval"] = None
    job["status"] = "running"
    AGENT_STORE.save_autonomy_job(job)


def cancel_autonomy_job(after_restart=False):
    job = st.session_state.autonomous_job
    step_index = (
        job["pending_approval"]["step_index"]
        if job["pending_approval"]
        else None
    )
    job["status"] = "cancelled"
    job["pending_approval"] = None
    AGENT_STORE.save_autonomy_job(job)
    if after_restart:
        detail = f"job={job['id']}; after_restart=true"
    else:
        detail = (
            f"job={job['id']}; step={step_index + 1}"
            if step_index is not None
            else f"job={job['id']}"
        )
    AGENT_STORE.log_event("autonomy_job_cancelled", detail)


def create_local_task(title, due_date=None, priority="Média"):
    AGENT_STORE.add_tasks(
        [title],
        due_date=due_date,
        priority=priority,
    )
    AGENT_STORE.log_event("task_created", "Tarefa criada pela interface.")


def list_local_tasks():
    return AGENT_STORE.list_tasks()


def update_local_task(task_id, status, due_date, priority):
    AGENT_STORE.update_task_status(task_id, status)
    AGENT_STORE.update_task_details(task_id, due_date, priority)
    AGENT_STORE.log_event("task_status_updated", f"status={status}")