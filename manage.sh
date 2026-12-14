#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$PROJECT_DIR/.env"
RUN_DIR="$PROJECT_DIR/.run"
LOG_DIR="$PROJECT_DIR/logs"
CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"

mkdir -p "$RUN_DIR" "$LOG_DIR"

if [[ ! -f "$ENV_FILE" ]]; then
    echo "未找到 $ENV_FILE，请先执行: cp .env.example .env"
    exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

MODEL_CONDA_ENV="${MODEL_CONDA_ENV:-base}"
BACKEND_CONDA_ENV="${BACKEND_CONDA_ENV:-tcm_agent}"
MODEL_PORT="${LOCAL_MODEL_PORT:-8001}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

is_running() {
    local pid_file="$1"
    [[ -f "$pid_file" ]] || return 1
    local pid
    pid="$(<"$pid_file")"
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

wait_for_url() {
    local name="$1"
    local url="$2"
    local pid_file="$3"
    local timeout_seconds="$4"
    local elapsed=0

    echo "等待${name}就绪: $url"
    while (( elapsed < timeout_seconds )); do
        if curl --silent --fail --max-time 2 "$url" >/dev/null 2>&1; then
            echo "${name}已就绪"
            return 0
        fi
        if ! is_running "$pid_file"; then
            echo "${name}进程已退出，请查看日志。"
            return 1
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    echo "等待${name}超时，进程仍可能在加载，请查看日志。"
    return 1
}

start_model() {
    local pid_file="$RUN_DIR/model.pid"
    if is_running "$pid_file"; then
        echo "模型服务已在运行 (PID $(<"$pid_file"))"
        return 0
    fi

    echo "启动模型服务，日志: $LOG_DIR/model.log"
    nohup bash -c '
        source "$1"
        conda activate "$2"
        cd "$3/LLaVA-NeXT-main"
        exec uvicorn local_api:app --host 127.0.0.1 --port "$4"
    ' _ "$CONDA_SH" "$MODEL_CONDA_ENV" "$PROJECT_DIR" "$MODEL_PORT" \
        >"$LOG_DIR/model.log" 2>&1 &
    echo $! >"$pid_file"

    if ! wait_for_url "模型服务" "http://127.0.0.1:$MODEL_PORT/health" "$pid_file" 300; then
        tail -n 40 "$LOG_DIR/model.log"
        return 1
    fi
}

start_backend() {
    local pid_file="$RUN_DIR/backend.pid"
    if is_running "$pid_file"; then
        echo "业务后端已在运行 (PID $(<"$pid_file"))"
        return 0
    fi

    echo "启动业务后端，日志: $LOG_DIR/backend.log"
    nohup bash -c '
        source "$1"
        conda activate "$2"
        export CUDA_VISIBLE_DEVICES="${BACKEND_CUDA_VISIBLE_DEVICES:-}"
        cd "$3"
        exec uvicorn backend.main:app --host 0.0.0.0 --port "$4"
    ' _ "$CONDA_SH" "$BACKEND_CONDA_ENV" "$PROJECT_DIR" "$BACKEND_PORT" \
        >"$LOG_DIR/backend.log" 2>&1 &
    echo $! >"$pid_file"

    if ! wait_for_url "业务后端" "http://127.0.0.1:$BACKEND_PORT/" "$pid_file" 180; then
        tail -n 40 "$LOG_DIR/backend.log"
        return 1
    fi
}

start_frontend() {
    local pid_file="$RUN_DIR/frontend.pid"
    if is_running "$pid_file"; then
        echo "前端已在运行 (PID $(<"$pid_file"))"
        return 0
    fi

    echo "启动前端，日志: $LOG_DIR/frontend.log"
    nohup bash -c '
        source "$1"
        conda activate "$2"
        cd "$3"
        exec python -m http.server "$4" --directory frontend
    ' _ "$CONDA_SH" "$BACKEND_CONDA_ENV" "$PROJECT_DIR" "$FRONTEND_PORT" \
        >"$LOG_DIR/frontend.log" 2>&1 &
    echo $! >"$pid_file"

    if ! wait_for_url "前端" "http://127.0.0.1:$FRONTEND_PORT/" "$pid_file" 30; then
        tail -n 40 "$LOG_DIR/frontend.log"
        return 1
    fi
}

stop_one() {
    local name="$1"
    local pid_file="$2"
    if ! is_running "$pid_file"; then
        echo "${name}未运行"
        rm -f "$pid_file"
        return 0
    fi

    local pid
    pid="$(<"$pid_file")"
    echo "停止${name} (PID $pid)"
    kill "$pid"
    for _ in {1..20}; do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "${name}尚未退出，请稍后再执行 status。"
        return 1
    fi
    rm -f "$pid_file"
}

show_status() {
    local name pid_file url
    while IFS='|' read -r name pid_file url; do
        if is_running "$pid_file"; then
            local pid
            pid="$(<"$pid_file")"
            if curl --silent --fail --max-time 2 "$url" >/dev/null 2>&1; then
                echo "[ready]  $name (PID $pid)"
            else
                echo "[loading] $name (PID $pid)"
            fi
        else
            echo "[stopped] $name"
        fi
    done <<EOF
模型服务|$RUN_DIR/model.pid|http://127.0.0.1:$MODEL_PORT/health
业务后端|$RUN_DIR/backend.pid|http://127.0.0.1:$BACKEND_PORT/
前端|$RUN_DIR/frontend.pid|http://127.0.0.1:$FRONTEND_PORT/
EOF
}

show_logs() {
    local service="${1:-all}"
    case "$service" in
        model) tail -n 100 -f "$LOG_DIR/model.log" ;;
        backend) tail -n 100 -f "$LOG_DIR/backend.log" ;;
        frontend) tail -n 100 -f "$LOG_DIR/frontend.log" ;;
        all) tail -n 60 "$LOG_DIR/model.log" "$LOG_DIR/backend.log" "$LOG_DIR/frontend.log" ;;
        *) echo "用法: bash manage.sh logs [model|backend|frontend|all]"; exit 1 ;;
    esac
}

case "${1:-}" in
    start)
        start_model
        start_backend
        start_frontend
        echo
        show_status
        echo "启动完成。建立 SSH 端口转发后访问 http://127.0.0.1:$FRONTEND_PORT"
        ;;
    stop)
        stop_one "前端" "$RUN_DIR/frontend.pid"
        stop_one "业务后端" "$RUN_DIR/backend.pid"
        stop_one "模型服务" "$RUN_DIR/model.pid"
        ;;
    restart)
        "$0" stop || true
        "$0" start
        ;;
    status)
        show_status
        ;;
    logs)
        show_logs "${2:-all}"
        ;;
    *)
        echo "用法: bash manage.sh {start|stop|restart|status|logs}"
        echo "日志: bash manage.sh logs [model|backend|frontend|all]"
        exit 1
        ;;
esac
