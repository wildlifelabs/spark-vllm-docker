SHELL := /bin/bash
# (C)2022-2026
# Version 1.4
# Written by Joe Cincotta
#

help: ## This help
	@echo "Quick environment setup"
	@echo -e "$$(grep -hE '^\S+:.*##' $(MAKEFILE_LIST) | sed -e 's/:.*##\s*/:/' -e 's/^\(.\+\):\(.*\)/\\x1b[36m\1\\x1b[m:\2/' | column -c2 -t -s :)"

rebuild-safe: ## Rebuild containers with latest stable vllm
	./build-and-copy.sh -c --rebuild-flashinfer --rebuild-vllm --force-download --vllm-ref v0.30.0

rebuild-latest: ## Rebuild containers and roll the dice
	./build-and-copy.sh -c --exp-b12x --rebuild-flashinfer --rebuild-vllm

rebuild-remote: ## Sync containers from docker hub
	./build-and-copy.sh -c --exp-b12x

qwen3.8-27b-nvfp4-dflash2: ## RUN
	./run-recipe.sh recipes/qwen3.8-27b-nvfp4-dflash2.yaml

qwen3.8-flash-next-nvfp4: ## RUN
	./run-recipe.sh recipes/qwen3.8-flash-next-nvfp4-cluster.yaml --earlyoom

qwen4-35b-a3b-nvfp4-cluster: ## RUN Qwen4 dual-Spark TP=2 from the 5ead head (standard recipe; ships mods/qwen4)
	./run-recipe.sh recipes/qwen4-35b-a3b-nvfp4-cluster.yaml --earlyoom

qwen4-35b-a3b-nvfp4-cluster-nomod: ## RUN Qwen4 dual-Spark TP=2 from the 5ead head (no mods; works on the current native vllm-node)
	./run-recipe.sh recipes/qwen4-35b-a3b-nvfp4-cluster-nomod.yaml --earlyoom
