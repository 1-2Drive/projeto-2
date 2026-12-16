#!/usr/bin/env bash
#
# Starts the live 3D sandbox: the Python decision server (scripts/serve_sandbox.py) and the
# Angular page (web/), and stops the server when the page is stopped with Ctrl+C.
#
#   scripts/run_web_ui.sh              install what is missing, start both, open the browser
#   scripts/run_web_ui.sh --check      only say what is installed and what is missing
#   scripts/run_web_ui.sh --no-open    do not open the browser
#   scripts/run_web_ui.sh --no-install stop instead of installing missing packages
#   scripts/run_web_ui.sh --help
#
# The Python virtual environment is looked for in venv/ and then in .venv/, at the root of the
# project. If neither exists, venv/ is created.
#
# What it installs when missing (once): the Python packages of requirements.txt into the
# virtual environment (fastapi and uvicorn came with the web UI) and the packages of
# web/package-lock.json into web/node_modules. Both are downloaded from the internet.
#
# Settings, all optional, as environment variables:
#   SERVER_PORT   port of the decision server (default 8770, the one the page expects)
#   UI_PORT       port of the page (default 4200)
#   SERVER_WAIT   seconds to wait for the server to train its models (default 180)

set -euo pipefail
trap 'echo "run_web_ui.sh: parou com um erro inesperado na linha $LINENO" >&2' ERR
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() { sed -n '3,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

check_only=0
open_browser=1
install=1
for argument in "$@"; do
    case "$argument" in
        --check) check_only=1 ;;
        --no-open) open_browser=0 ;;
        --no-install) install=0 ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            usage
            exit 2
            ;;
    esac
done

SERVER_PORT="${SERVER_PORT:-8770}"
UI_PORT="${UI_PORT:-4200}"
SERVER_WAIT="${SERVER_WAIT:-180}"
DEFAULT_SERVER_PORT=8770 # DEFAULT_SERVER in web/src/app/sandbox/sandbox.service.ts
MIN_NODE_MAJOR=20
MIN_NODE_MINOR=19 # the Angular packages of the lock file need Node 20.19 or later
server_url="http://127.0.0.1:$SERVER_PORT"
server_log="$(mktemp "${TMPDIR:-/tmp}/sandbox_server.XXXXXX")"
server_pid=""

# ----------------------------------------------------------------------------- what is there
# The virtual environment is venv/ on some machines and .venv/ on others (the team's documents use
# .venv/). When there is none, venv/ is created further down, with the other installs.
venv_dir=""
for candidate in venv .venv; do
    if [ -f "$candidate/bin/activate" ]; then venv_dir="$candidate"; break; fi
done
venv_ready=1
python_ready=1
if [ -n "$venv_dir" ]; then
    # shellcheck disable=SC1090,SC1091
    source "$venv_dir/bin/activate"
    python -c "import fastapi, uvicorn" 2> /dev/null || python_ready=0
else
    venv_ready=0
    python_ready=0
fi

node_version="$(node --version 2> /dev/null || true)" # for example v20.19.2
node_ready=0
if [[ "$node_version" =~ ^v([0-9]+)\.([0-9]+) ]]; then
    major="${BASH_REMATCH[1]}"
    minor="${BASH_REMATCH[2]}"
    if [ "$major" -gt "$MIN_NODE_MAJOR" ] || { [ "$major" -eq "$MIN_NODE_MAJOR" ] && [ "$minor" -ge "$MIN_NODE_MINOR" ]; }; then node_ready=1; fi
fi
npm_ready=1
command -v npm > /dev/null 2>&1 || npm_ready=0
# npm writes node_modules/.package-lock.json at the end of every install. When package-lock.json is
# newer (a pull added or changed packages), the installed packages are out of date.
web_ready=1
web_state=""
if [ ! -d web/node_modules ]; then
    web_ready=0
elif [ ! -f web/node_modules/.package-lock.json ] || [ web/package-lock.json -nt web/node_modules/.package-lock.json ]; then
    web_ready=0
    web_state=" (desatualizados)"
fi

yes_no() { if [ "$1" -eq 1 ]; then echo "sim"; else echo "NÃO"; fi; }
echo "Ambiente virtual Python: ${venv_dir:-venv/ ou .venv}/           $(yes_no "$venv_ready")"
echo "Servidor de decisão: fastapi e uvicorn                 $(yes_no "$python_ready")"
echo "Página: Node $MIN_NODE_MAJOR.$MIN_NODE_MINOR ou posterior (encontrado: ${node_version:-nenhum})   $(yes_no "$node_ready")"
echo "Página: npm                                            $(yes_no "$npm_ready")"
echo "Página: pacotes em web/node_modules                    $(yes_no "$web_ready")$web_state"
if [ "$check_only" -eq 1 ]; then
    if [ "$venv_ready$python_ready$node_ready$npm_ready$web_ready" = 11111 ]; then exit 0; else exit 1; fi
fi

if [ "$node_ready" -eq 0 ] || [ "$npm_ready" -eq 0 ]; then
    echo
    echo "É preciso o Node $MIN_NODE_MAJOR.$MIN_NODE_MINOR ou posterior, com o npm. Este script não o instala."
    exit 1
fi

# ----------------------------------------------------------------------------- one-time installs
if [ "$python_ready" -eq 0 ] || [ "$web_ready" -eq 0 ]; then
    if [ "$install" -eq 0 ]; then
        echo
        echo "Faltam pacotes e foi pedido --no-install. Para os instalar:"
        if [ "$venv_ready" -eq 0 ]; then echo "  python3 -m venv venv"; fi
        if [ "$python_ready" -eq 0 ]; then echo "  ${venv_dir:-venv}/bin/pip install -r requirements.txt"; fi
        if [ "$web_ready" -eq 0 ]; then echo "  (cd web && npm ci)"; fi
        exit 1
    fi
    if [ "$venv_ready" -eq 0 ]; then
        if ! command -v python3 > /dev/null 2>&1; then
            echo
            echo "É preciso o Python 3 para criar o ambiente virtual. Este script não o instala."
            exit 1
        fi
        echo
        echo "A criar o ambiente virtual em venv/ ..."
        venv_existed=0
        if [ -e venv ]; then venv_existed=1; fi
        if ! python3 -m venv venv; then
            echo "Não foi possível criar o ambiente virtual (em Debian e Ubuntu pode faltar o pacote python3-venv)."
            # A half-made venv/ would be taken for a real one next time. One that was already there is left alone.
            if [ "$venv_existed" -eq 0 ]; then rm -rf venv; fi
            exit 1
        fi
        venv_dir=venv
        # shellcheck disable=SC1091
        source venv/bin/activate
    fi
    if [ "$python_ready" -eq 0 ]; then
        echo
        echo "A instalar os pacotes Python de requirements.txt em $venv_dir/ ..."
        python -m pip install -r requirements.txt
    fi
    if [ "$web_ready" -eq 0 ]; then
        # npm ci installs exactly what package-lock.json says and does not change that file.
        echo
        echo "A instalar os pacotes da página em web/node_modules (algumas centenas de MB) ..."
        (cd web && npm ci)
    fi
fi

# ----------------------------------------------------------------------------- the decision server
# server_health: prints what the server answers on /health; fails if nothing answers.
server_health() {
    python -c "import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1], timeout=2).read().decode())" "$server_url/health" 2> /dev/null
}
server_answers() { server_health > /dev/null; }

# Called by the EXIT trap, which shellcheck cannot see (hence its "unreachable" note).
# shellcheck disable=SC2317
stop_server() {
    if [ -n "$server_pid" ] && kill -0 "$server_pid" 2> /dev/null; then
        echo
        echo "A parar o servidor de decisão ..."
        kill "$server_pid" 2> /dev/null || true
        wait "$server_pid" 2> /dev/null || true
    fi
    rm -f "$server_log"
}
trap stop_server EXIT
trap 'exit 130' INT TERM

echo
if server_answers; then
    echo "Já há um servidor de decisão a responder em $server_url; é esse que a página vai usar."
else
    echo "A arrancar o servidor de decisão em $server_url (treina os modelos primeiro; registo em $server_log) ..."
    python scripts/serve_sandbox.py --port "$SERVER_PORT" > "$server_log" 2>&1 &
    server_pid=$!
    waited=0
    until server_answers; do
        if ! kill -0 "$server_pid" 2> /dev/null; then
            echo "O servidor de decisão terminou antes de responder. O que escreveu:"
            sed 's/^/  /' "$server_log"
            server_pid=""
            exit 1
        fi
        if [ "$waited" -ge "$SERVER_WAIT" ]; then
            echo "O servidor de decisão não respondeu em $SERVER_WAIT s (SERVER_WAIT=... dá-lhe mais tempo). O que escreveu:"
            sed 's/^/  /' "$server_log"
            exit 1
        fi
        sleep 1
        waited=$((waited + 1))
        if [ $((waited % 10)) -eq 0 ]; then echo "  ... à espera há $waited s"; fi
    done
    echo "Servidor pronto ao fim de $waited s: $(server_health || true)"
fi

# ----------------------------------------------------------------------------- the page
page_url="http://localhost:$UI_PORT/"
# The page looks for the server on port 8770 unless the address says otherwise.
if [ "$SERVER_PORT" != "$DEFAULT_SERVER_PORT" ]; then page_url="${page_url}?server=$server_url"; fi

serve=(npm start -- --port "$UI_PORT")
if [ "$open_browser" -eq 1 ] && [ "$SERVER_PORT" = "$DEFAULT_SERVER_PORT" ]; then serve+=(--open); fi

echo
echo "A arrancar a página. Abrir: $page_url"
echo "Ctrl+C pára a página e o servidor."
echo
cd web
# NG_CLI_ANALYTICS=false: the Angular tools do not stop to ask about usage statistics on the first run.
# Stopping the page with Ctrl+C ends it with an error code, which is not an error of this script.
status=0
NG_CLI_ANALYTICS=false "${serve[@]}" || status=$?
exit "$status"

