# InsureLLM: develop, train on Modal, publish to Hugging Face.
#
# Needs GNU make and uv. On Windows: `winget install ezwinports.make`. Recipes are plain uv
# commands, so they run the same from PowerShell (cmd.exe) and Git Bash (sh), and each one also
# works without make: copy the command after the target name.
#
# Modal stages run one at a time; each waits until its stage has finished. --detach keeps a long
# stage running if your terminal closes. Extra options for any Modal stage go in ARGS, e.g.
#   make modal-sft ARGS="--method lora"      make modal-push ARGS="--public --repo-id me/name"

ARGS ?=
# Track B needs only a small general-text file; Track A pretrains on 2.5B tokens.
GENERAL_TOKENS ?= 20000000
# Policy-text sections the teacher writes questions for (more = better coverage, more API cost).
CHUNKS ?= 600
Q ?= What is the co-payment in Arogya Sanjeevani?
# The tiny CPU run gets its own home: inside artifacts/, its small tokenizer would be reused
# by a later full `prepare`.
TINY_HOME := $(CURDIR)/artifacts/tiny-run
MODAL := uv run modal run modal_app.py

empty :=
INDENT := $(empty)  $(empty)

.DEFAULT_GOAL := help
.PHONY: help install lint format test check smoke clean fetch tiny-run chat ollama-model \
	modal-setup modal-secrets modal-ls modal-apps \
	modal-prepare modal-sft-data modal-dapt modal-sft modal-eval-base modal-eval modal-ask \
	modal-push modal-track-b \
	modal-prepare-full modal-pretrain modal-cpt modal-slm-sft modal-slm-export modal-eval-slm \
	modal-push-slm modal-track-a

help:
	$(info InsureLLM: an insurance-domain LLM for Indian and US policy documents, trained on Modal)
	$(info )
	$(info Develop)
	$(info $(INDENT)make install          install the locked dependencies into .venv)
	$(info $(INDENT)make check            lint, format check and tests, as CI runs them)
	$(info $(INDENT)make test             tests only (48, CPU, under a minute))
	$(info $(INDENT)make format           format the code and apply safe lint fixes)
	$(info $(INDENT)make smoke            both tracks end to end on CPU, offline (~15 min))
	$(info $(INDENT)make clean            delete caches, never data or training outputs)
	$(info )
	$(info Data)
	$(info $(INDENT)make fetch            download the PDFs in data/sources.txt into data/pdfs)
	$(info $(INDENT)make tiny-run         Track A on CPU with a tiny model, needs internet)
	$(info )
	$(info Use the model on this computer)
	$(info $(INDENT)make ollama-model     build the GPU/CPU model in Ollama from artifacts/runs/hf_sft)
	$(info $(INDENT)make chat             chat page at http://127.0.0.1:7860 (Ollama if built, else PyTorch))
	$(info )
	$(info Modal, once)
	$(info $(INDENT)make modal-setup      log in to Modal in your browser)
	$(info $(INDENT)make modal-secrets HF_TOKEN=hf_... LLM_BASE_URL=https://.../v1 LLM_API_KEY=... LLM_MODEL=...)
	$(info $(INDENT)                      store the keys as Modal secrets (or ANTHROPIC_API_KEY=... for Claude))
	$(info )
	$(info Track B: fine-tune Qwen2.5-1.5B-Instruct (recommended))
	$(info $(INDENT)make modal-track-b    every stage below, in order)
	$(info $(INDENT)make modal-prepare    corpus, tokenizer and retrieval index (16 CPUs))
	$(info $(INDENT)make modal-sft-data   training questions from the teacher (CHUNKS=$(CHUNKS); try CHUNKS=20 first))
	$(info $(INDENT)make modal-dapt       domain-adaptive pretraining (H100))
	$(info $(INDENT)make modal-sft        instruction tuning (H100))
	$(info $(INDENT)make modal-eval-base  score the original model, the baseline)
	$(info $(INDENT)make modal-eval       score your fine-tuned model)
	$(info $(INDENT)make modal-ask Q="..."  ask the fine-tuned model one question)
	$(info $(INDENT)make modal-push       upload it to Hugging Face, private by default)
	$(info )
	$(info Track A: 100M model from scratch (optional, ~2.5 h of H100))
	$(info $(INDENT)make modal-track-a    every stage below, in order (needs modal-sft-data))
	$(info $(INDENT)make modal-prepare-full  the 2.5B-token general corpus)
	$(info $(INDENT)make modal-pretrain   pretrain on general English)
	$(info $(INDENT)make modal-cpt        continued pretraining on insurance text)
	$(info $(INDENT)make modal-slm-sft    instruction tuning)
	$(info $(INDENT)make modal-slm-export the SLM as a Hugging Face Llama folder)
	$(info $(INDENT)make modal-eval-slm   score the SLM)
	$(info $(INDENT)make modal-push-slm   upload the SLM to Hugging Face)
	$(info )
	$(info Inspect)
	$(info $(INDENT)make modal-ls         list the training runs on the Modal Volume)
	$(info $(INDENT)make modal-apps       list running and recent Modal apps)
	$(info )
	$(info Options: ARGS="..." for any Modal stage, e.g. make modal-push ARGS="--public")
	@cd .

# Develop

install:
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest

check: install lint test

smoke:
	uv run python scripts/smoke_offline.py

clean:
	uv run --no-project python -c "import pathlib, shutil; dirs = ['.pytest_cache', '.ruff_cache', 'dist', '__pycache__', *pathlib.Path('src').rglob('__pycache__'), *pathlib.Path('tests').rglob('__pycache__'), *pathlib.Path('scripts').rglob('__pycache__')]; [shutil.rmtree(d, ignore_errors=True) for d in dirs]"

#  Data

fetch:
	uv run insurellm fetch

tiny-run: export INSURELLM_HOME = $(TINY_HOME)
tiny-run:
	uv run insurellm prepare --general-tokens 2000000 --tokenizer-docs 2000
	uv run insurellm pretrain --preset tiny --max-steps 30 --seq-len 256 --micro-batch 8 --grad-accum 1
	uv run insurellm cpt --seq-len 256 --micro-batch 8 --grad-accum 1

chat:
	uv run python scripts/chat_app.py $(ARGS)

ollama-model:
	ollama create insurellm -f ollama/Modelfile --quantize q8_0

# Modal, once

modal-setup:
	uv run modal setup

# --force replaces a secret that already exists. Modal checks every secret before any stage
# starts, so both are needed even for `prepare`. The teacher (`llm` secret) is an OpenAI-style
# provider such as Mesh (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL) or Anthropic (ANTHROPIC_API_KEY).
# Your shell may keep these values in its history; the Secrets page on modal.com avoids that.
SECRETS_USAGE := Usage: make modal-secrets HF_TOKEN=hf_... LLM_BASE_URL=https://.../v1 LLM_API_KEY=... LLM_MODEL=... (or ANTHROPIC_API_KEY=sk-ant-... instead of the three LLM_ values)
modal-secrets:
ifndef HF_TOKEN
	$(error $(SECRETS_USAGE))
endif
ifdef ANTHROPIC_API_KEY
	@uv run modal secret create --force huggingface HF_TOKEN=$(HF_TOKEN)
	@uv run modal secret create --force llm ANTHROPIC_API_KEY=$(ANTHROPIC_API_KEY)
else ifeq ($(and $(LLM_BASE_URL),$(LLM_API_KEY),$(LLM_MODEL)),)
	$(error $(SECRETS_USAGE))
else
	@uv run modal secret create --force huggingface HF_TOKEN=$(HF_TOKEN)
	@uv run modal secret create --force llm LLM_BASE_URL=$(LLM_BASE_URL) LLM_API_KEY=$(LLM_API_KEY) LLM_MODEL=$(LLM_MODEL)
endif

# Track B: fine-tune an open model

modal-prepare:
	uv run modal run --detach modal_app.py::prepare --general-tokens $(GENERAL_TOKENS) $(ARGS)

modal-sft-data:
	$(MODAL)::sft_data --chunks $(CHUNKS) $(ARGS)

modal-dapt:
	uv run modal run --detach modal_app.py::hf_dapt $(ARGS)

modal-sft:
	uv run modal run --detach modal_app.py::hf_sft $(ARGS)

modal-eval-base:
	$(MODAL)::evaluate --backend base $(ARGS)

modal-eval:
	$(MODAL)::evaluate --backend hf $(ARGS)

modal-ask:
	$(MODAL)::ask --backend hf --question "$(Q)" $(ARGS)

modal-push:
	$(MODAL)::push_to_hub --track hf $(ARGS)

# Prerequisites run left to right, each after the previous one finished (don't use make -j).
modal-track-b: modal-prepare modal-sft-data modal-dapt modal-sft modal-eval-base modal-eval

# Track A: small model from scratch

modal-prepare-full:
	uv run modal run --detach modal_app.py::prepare $(ARGS)

modal-pretrain:
	uv run modal run --detach modal_app.py::pretrain $(ARGS)

modal-cpt:
	$(MODAL)::cpt $(ARGS)

modal-slm-sft:
	$(MODAL)::slm_sft $(ARGS)

modal-slm-export:
	$(MODAL)::slm_export $(ARGS)

modal-eval-slm:
	$(MODAL)::evaluate --backend slm $(ARGS)

modal-push-slm:
	$(MODAL)::push_to_hub --track slm $(ARGS)

modal-track-a: modal-prepare-full modal-pretrain modal-cpt modal-slm-sft modal-slm-export modal-eval-slm

# Inspect

modal-ls:
	uv run modal volume ls insurellm artifacts/runs

modal-apps:
	uv run modal app list
