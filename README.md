# Engenharia de IA Aplicada

Repositório de estudos da pós-graduação em **Engenharia de IA Aplicada**. Cada pasta corresponde a um módulo do curso e contém projetos desenvolvidos ao longo das aulas.

## Estrutura

```
engenharia-ia-aplicada/
├── modulo01-fundamentos-de-ia-e-llms-para-programadores/
│   ├── 01-neural-network/              # Classificador com TensorFlow.js
│   └── 02-Sistemas-Recomendacao/       # Recomendação de produtos no browser
├── modulo02-integracao-apis-llms/
│   ├── 01-smart-model-router-gateway/  # Gateway HTTP com roteamento de modelos
│   ├── 02-langchain-intro/             # Primeiro grafo LangGraph (sem LLM)
│   ├── 03-medical-appointment/         # Prompt chaining + structured output
│   ├── 04-song-highlights/             # Chatbot musical com memória (LangGraph)
│   ├── 05-safeguard-prompt-injection/  # Guardrails e segurança com LLM
│   └── 06-rag-neo4j-students/          # RAG com Neo4j e Cypher
├── modulo03-mcp-na-pratica/
│   ├── 01-multiple-mcp-tools/          # Agente autônomo com múltiplos servidores MCP + tool nativa
│   ├── 02-google-trends-agent/         # Prompt chaining com tool de Google Trends (SerpAPI)
│   ├── 03-dev-instructions-agents/     # Agentes de desenvolvimento declarativos (.agent.md) do GitHub Copilot
│   ├── 04-skills/                      # Agent Skills — capacidades empacotadas em Markdown, alternativa ao MCP
│   ├── 05-mcps-do-zero/                # Servidor MCP construído do zero (tools, resource, prompt)
│   ├── 06-your-legacy-api-as-mcp/      # API REST legada embrulhada como MCP sem modificá-la
│   └── 07-api-security-auth-rate-limiting/ # JWT, Service Tokens, RBAC e rate limiting
├── modulo04-criacao-agentes-autonomos/
│   ├── 01-padroes-de-raciocinio-e-execucao/          # OpsPilot: ReAct, Plan-and-Execute e Reflection (Spec Kit)
│   ├── 02-function-calling-e-tool-use/               # OpsPilot: POST /chat, SQLite, runbook, provedores, MCP e conversa persistente
│   └── 03-memoria-e-reflexao-em-agentes-autonomos/   # OpsPilot: memória semântica com embeddings locais e refletor de aprendizado
├── modulo05-ferramentas-de-IA-para-UI-UX/
│   ├── 01-discovery-e-refinamento/       # Prompts versionados: refinamento, Mermaid, UX writing e backlog a partir de feedback
│   ├── 02-prototipacao-e-design-to-code/ # Pix App (Angular 21): design tokens, Figma e Stitch para código, a11y
│   ├── 03-agentes-de-codigo-com-openspec/ # CFP Platform (Nx + NestJS + Angular) implementada por agente via OpenSpec
│   ├── 04-testes-e2e-com-ia/             # Cypress tradicional, cy.prompt e Playwright MCP na mesma tela
│   └── 05-ia-integrada-ao-app/           # Brag-Bot: Angular SSR + flow do Genkit (Gemini) com schema Zod
└── modulo06-aiops-engenharia-agentica/
    ├── 01-fundamentos-e-iac-copilot/          # Nexus (CrewAI + Groq): agentes por papéis, Terraform gerado e auditado (Checkov, OPA)
    ├── 02-kubernetes-gitops-e-troubleshooting/ # Manifestos K8s, GitOps, canary e SRE de plantão em ReAct com self-healing
    ├── 03-aiops-preditivo-e-chatops/          # NL → PromQL, alerta preditivo, dashboard do Grafana e ChatOps em Streamlit
    ├── 04-devsecops-cicd-e-finops/            # Triagem do Trivy (backdoor XZ), cache em CI e caça a recursos zumbis
    ├── 05-runbooks-guardrails-e-orquestracao/ # RAG de runbook, dry-run com aprovação humana e orquestração hierárquica
    └── 06-plataforma-nexus-no-kubernetes/     # Nexus completo: Docker, Minikube, LocalStack, painel Streamlit e Ollama
```

## Módulos

### Módulo 01 — Fundamentos de IA e LLMs para Programadores

Introdução prática a redes neurais com TensorFlow.js, cobrindo arquitetura de modelos, codificação de features, treinamento no browser e inferência.

| Projeto | Descrição |
| ------- | --------- |
| [01-neural-network](./modulo01-fundamentos-de-ia-e-llms-para-programadores/01-neural-network/) | Rede neural que classifica usuários em categorias (premium, medium, basic) com TensorFlow.js |
| [02-Sistemas-Recomendacao](./modulo01-fundamentos-de-ia-e-llms-para-programadores/02-Sistemas-Recomendacao/) | Sistema de recomendação de produtos para e-commerce com TensorFlow.js, Web Worker e arquitetura MVC |

### Módulo 02 — Integração com APIs de LLMs

Integração de aplicações Node.js com APIs de modelos de linguagem, do roteamento inteligente até RAG com banco de grafos, passando por LangGraph, prompt chaining e segurança.

| Projeto | Descrição |
| ------- | --------- |
| [01-smart-model-router-gateway](./modulo02-integracao-apis-llms/01-smart-model-router-gateway/) | Gateway HTTP com Fastify que roteia requisições para o melhor modelo LLM via OpenRouter (por preço, throughput ou latência) |
| [02-langchain-intro](./modulo02-integracao-apis-llms/02-langchain-intro/) | Primeiro grafo LangGraph: StateGraph + Zod state + nós puros + edges condicionais, sem chamadas ao LLM |
| [03-medical-appointment](./modulo02-integracao-apis-llms/03-medical-appointment/) | Prompt chaining com LangGraph: LLM extrai intent, código agenda/cancela, LLM gera resposta — Zod structured output e factory pattern |
| [04-song-highlights](./modulo02-integracao-apis-llms/04-song-highlights/) | Chatbot musical CLI com grafo LangGraph, checkpointer Postgres, extração de preferências com Zod e persistência em SQLite |
| [05-safeguard-prompt-injection](./modulo02-integracao-apis-llms/05-safeguard-prompt-injection/) | Demonstração de ataques de prompt injection e defesa com guardrails baseados em LLM; RBAC admin vs member via MCP |
| [06-rag-neo4j-students](./modulo02-integracao-apis-llms/06-rag-neo4j-students/) | API de análise de vendas que converte linguagem natural em Cypher, executa no Neo4j e retorna respostas analíticas com autocorreção e multi-step |

### Módulo 03 — MCP na Prática

Aprofundamento em Model Context Protocol (MCP): múltiplos servidores MCP simultâneos, agentes com autonomia real de orquestração, MCP do zero, modernização de APIs legadas, segurança/governança e publicação de servidores MCP.

| Projeto | Descrição |
| ------- | --------- |
| [01-multiple-mcp-tools](./modulo03-mcp-na-pratica/01-multiple-mcp-tools/) | Agente autônomo que resolve um pipeline de dados (CSV → JSON → MongoDB → relatório) combinando 2 servidores MCP (filesystem + MongoDB) com uma tool nativa do LangChain, orquestrado por `createAgent` em vez de nós de grafo explícitos |
| [02-google-trends-agent](./modulo03-mcp-na-pratica/02-google-trends-agent/) | Agente LangGraph de prompt chaining linear (`researcher` → `responder`) que responde perguntas de estratégia de conteúdo usando dados reais do Google Trends via SerpAPI, embrulhado como tool nativa do LangChain |
| [03-dev-instructions-agents](./modulo03-mcp-na-pratica/03-dev-instructions-agents/) | Instruções declarativas (`.agent.md`) para agentes de desenvolvimento do GitHub Copilot: um agente genérico de código e um pipeline de 3 agentes (planner → generator → healer) para automação de testes Playwright |
| [04-skills](./modulo03-mcp-na-pratica/04-skills/) | Agent Skills — pacotes de instrução em Markdown (`SKILL.md`) carregados sob demanda pelo próprio agente, em contraste com tools/MCP |
| [05-mcps-do-zero](./modulo03-mcp-na-pratica/05-mcps-do-zero/) | Servidor MCP construído do zero (`ciphersuite-mcp`) com o SDK oficial: tools de criptografia AES-256-CBC, resource, prompt e testes via `Client` MCP real sobre transporte STDIO |
| [06-your-legacy-api-as-mcp](./modulo03-mcp-na-pratica/06-your-legacy-api-as-mcp/) | MCP server (`customers-mcp`) que embrulha uma API REST legada (Fastify + MongoDB) sem modificá-la, em arquitetura de 4 camadas com schemas Zod compartilhados |
| [07-api-security-auth-rate-limiting](./modulo03-mcp-na-pratica/07-api-security-auth-rate-limiting/) | Segurança e governança: JWT para usuários, Service Tokens para M2M, RBAC admin/member, rate limiting por token e hierarquia de erros de domínio |

### Módulo 04 — Criação de Agentes Autônomos

Construção incremental do **OpsPilot**, um copiloto de plantão / incident commander de um e-commerce fictício, com LangChain/LangGraph sobre OpenRouter e desenvolvimento guiado por especificação (Spec Kit). Cada projeto corresponde a uma unidade do curso; a unidade 01 do curso (arquitetura de agentes de código) foi pulada, então o projeto `01` daqui é a unidade 02 de lá. Roteiro completo em [`modulo04-criacao-agentes-autonomos/README.md`](./modulo04-criacao-agentes-autonomos/README.md).

| Projeto | Descrição |
| ------- | --------- |
| [01-padroes-de-raciocinio-e-execucao](./modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/) | Núcleo de raciocínio do OpsPilot: ReAct e Plan-and-Execute atrás de uma interface comum, trace tipado, métricas, arena e bench (C1/C2/C3), mais a camada de Reflection como decorator (specs 001–003) |
| [02-function-calling-e-tool-use](./modulo04-criacao-agentes-autonomos/02-function-calling-e-tool-use/) | Evolução do OpsPilot: endpoint `POST /chat`, persistência real com `node:sqlite`, tool de runbook, tool de status de provedores externos, servidor MCP de operações e conversa persistente (specs 004–008) |
| [03-memoria-e-reflexao-em-agentes-autonomos](./modulo04-criacao-agentes-autonomos/03-memoria-e-reflexao-em-agentes-autonomos/) | Memória de longo prazo do OpsPilot: embeddings locais (`all-MiniLM-L6-v2`), vector store em SQLite com `remember`/`recall`/`forget` por usuário, memórias injetadas no `/chat`, refletor que aprende fatos duráveis em segundo plano e tool `forget_preference` (specs 009–010) |

### Módulo 05 — Ferramentas de IA para UI/UX

A IA como ferramenta de quem constrói produto digital, acompanhando um produto da ideia à produção: refinamento de requisitos, prototipação e design → código, implementação por agente guiada por spec, testes E2E com IA e, por fim, IA dentro do próprio app. Roteiro completo em [`modulo05-ferramentas-de-IA-para-UI-UX/README.md`](./modulo05-ferramentas-de-IA-para-UI-UX/README.md).

| Projeto | Descrição |
| ------- | --------- |
| [01-discovery-e-refinamento](./modulo05-ferramentas-de-IA-para-UI-UX/01-discovery-e-refinamento/) | Prompts versionados (sem app): estressar o requisito do Pix Agendado, fluxo em Mermaid, mensagens de UX writing em JSON e backlog priorizado a partir de feedback bruto com PII |
| [02-prototipacao-e-design-to-code](./modulo05-ferramentas-de-IA-para-UI-UX/02-prototipacao-e-design-to-code/) | Pix App em Angular 21: design tokens gerados de um briefing, extrato a partir do Figma, comprovante a partir do Google Stitch, modal acessível e Angular CLI MCP |
| [03-agentes-de-codigo-com-openspec](./modulo05-ferramentas-de-IA-para-UI-UX/03-agentes-de-codigo-com-openspec/) | Plataforma de Call for Papers num monorepo Nx (NestJS + Angular + tipos compartilhados) implementada por um agente a partir de changes OpenSpec |
| [04-testes-e2e-com-ia](./modulo05-ferramentas-de-IA-para-UI-UX/04-testes-e2e-com-ia/) | Testes E2E da mesma tela com Cypress tradicional (via OpenSpec), `cy.prompt` em linguagem natural e Playwright MCP |
| [05-ia-integrada-ao-app](./modulo05-ferramentas-de-IA-para-UI-UX/05-ia-integrada-ao-app/) | Brag-Bot: Angular SSR com `POST /api/brag` chamando um flow do Genkit (Gemini 2.5 Flash) com schema Zod; regras do agente em `GEMINI.md` |

### Módulo 06 — AIOps e Engenharia Agêntica

A IA vai para a operação: o **Nexus**, um esquadrão de agentes em Python com **CrewAI** e Llama na Groq, escreve e audita Terraform, opera Kubernetes, prevê incidentes, atende no chat, tria vulnerabilidades, otimiza pipelines, corta custos, consulta runbooks sob guardrails e, coordenado por um gerente, responde a uma crise multidomínio. No fim, vira uma plataforma em container no Minikube, com LocalStack, painel Streamlit e LLM local (Ollama). As 13 aulas do curso, que compartilham um único código, foram agrupadas por tema em 6 projetos. Roteiro completo em [`modulo06-aiops-engenharia-agentica/README.md`](./modulo06-aiops-engenharia-agentica/README.md).

| Projeto | Descrição |
| ------- | --------- |
| [01-fundamentos-e-iac-copilot](./modulo06-aiops-engenharia-agentica/01-fundamentos-e-iac-copilot/) | CrewAI (`Agent`, `Task`, `Crew`, `@tool`), LLM central via LiteLLM, RAG de normas e IaC Copilot: arquiteto gera `main.tf`, auditor valida com Checkov real e regras de governança |
| [02-kubernetes-gitops-e-troubleshooting](./modulo06-aiops-engenharia-agentica/02-kubernetes-gitops-e-troubleshooting/) | Manifestos gerados por template, reconciliação real ou GitOps simulado, canary go/no-go e SRE de plantão em ReAct (Prometheus, Jaeger, pod) com self-healing |
| [03-aiops-preditivo-e-chatops](./modulo06-aiops-engenharia-agentica/03-aiops-preditivo-e-chatops/) | NL → PromQL, alerta preditivo de saturação de disco, dashboard dinâmico do Grafana e simulador de Slack em Streamlit com trava humana |
| [04-devsecops-cicd-e-finops](./modulo06-aiops-engenharia-agentica/04-devsecops-cicd-e-finops/) | Tools que leem arquivos reais: triagem do scan Trivy (CVE-2024-3094), otimização de GitHub Actions com cache e auditoria FinOps de zumbis e rightsizing |
| [05-runbooks-guardrails-e-orquestracao](./modulo06-aiops-engenharia-agentica/05-runbooks-guardrails-e-orquestracao/) | RAG de runbook com post-mortem, dry-run com aprovação humana dentro da tool e projeto final com `Process.hierarchical` e Nexus Manager |
| [06-plataforma-nexus-no-kubernetes](./modulo06-aiops-engenharia-agentica/06-plataforma-nexus-no-kubernetes/) | Nexus completo em imagem Docker, Job no Minikube com Secret e limites, LocalStack com boto3, painel Streamlit no cluster e Ollama |

## Stack

- **TensorFlow.js** — redes neurais e sistemas de recomendação no browser e Node.js
- **Node.js** + **TypeScript** — backend e integrações com APIs (execução nativa de `.ts` sem compilação)
- **LangGraph** — grafos de estado para fluxos conversacionais com LLMs (nós, edges condicionais, checkpointer, store)
- **LangChain** — integração com modelos de linguagem e saída estruturada (`withStructuredOutput`)
- **Fastify** — servidor HTTP com validação de schema via JSON Schema
- **OpenRouter** — acesso a múltiplos modelos LLM com roteamento automático
- **Zod** — validação e tipagem de saídas estruturadas dos LLMs
- **PostgreSQL** — persistência de sessão do LangGraph (checkpointer e store)
- **SQLite / knex** — persistência leve de preferências de usuário entre sessões (módulo 02)
- **Web Workers** — treinamento de modelos no browser sem bloquear a UI
- **MCP (Model Context Protocol)** — `@langchain/mcp-adapters` conectando LLMs a servidores externos (filesystem, MongoDB) via STDIO; construção de servidores próprios com o SDK oficial `@modelcontextprotocol/sdk` (tools, resources, prompts)
- **SerpAPI** — dados reais do Google Trends consumidos como tool nativa do LangChain
- **GitHub Copilot Agents** — instruções declarativas (`.agent.md`) empacotando persona, ferramentas restritas e fluxo de trabalho sem código
- **Agent Skills** — capacidades empacotadas em Markdown (`SKILL.md`) carregadas sob demanda pelo agente, alternativa ao MCP para contexto/instruções
- **Spec Kit** — Spec-Driven Development: constituição, spec, plano e tarefas versionados antes do código, executados pelo agente de código via comandos `speckit.*`
- **Padrões de raciocínio de agentes** — ReAct (`createReactAgent`), Plan-and-Execute (`StateGraph` planner/executor/replanner) e Reflection (crítico como decorator), comparados em arena e bench
- **SQLite nativo (`node:sqlite`)** — persistência real do OpsPilot via `DatabaseSync`, sem servidor externo, também usado como vector store (vetores em BLOB, busca por força bruta)
- **Transformers.js (`@huggingface/transformers`)** — embeddings locais com `all-MiniLM-L6-v2`, sem API key, para a memória semântica de longo prazo
- **Google AI Studio / Gemini** — playground para prompts estruturados (system instructions, temperature, structured output) e modelo do app do módulo 05
- **Mermaid.js** — diagramas de fluxo como código, gerados por LLM
- **Angular 21** — standalone components, signals, `input()`/`output()`, control flow `@if`/`@for`, rotas lazy e SSR (`@angular/ssr`)
- **Design tokens (CSS Custom Properties)** — design system consumido por componentes gerados por IA; Figma Dev Mode e Google Stitch como entradas de design
- **Nx + NestJS** — monorepo com API validada por `class-validator` e tipos compartilhados com o front
- **OpenSpec** — spec-driven leve (change, delta specs, archive) guiando o agente de código por comandos `/opsx:*`
- **Cypress** — testes E2E tradicionais e em linguagem natural com `cy.prompt`
- **Playwright MCP** — o agente operando o navegador pela árvore de acessibilidade
- **Genkit** — flows de IA com schema Zod no servidor, com Developer UI
- **Angular CLI MCP / `GEMINI.md`** — contexto e regras para o agente de código gerar Angular atual
- **Python** — linguagem do módulo 06 (3.10 a 3.13)
- **CrewAI** — agentes por papéis (`Agent`, `Task`, `Crew`), processos sequencial e hierárquico, `@tool`
- **LiteLLM + Groq** — modelo central `groq/llama-3.1-8b-instant` com interface única para qualquer provedor
- **Terraform, Checkov e OPA** — IaC gerada por agente, scanner estático real e políticas de negócio
- **Kubernetes (`kubectl`, Minikube)** — manifestos, reconciliação, canary, troubleshooting, Secret, Job e limites de recurso
- **Prometheus, Jaeger e Grafana** — métricas, traces e dashboards (simulados ou gerados nos labs)
- **Streamlit** — simulador de ChatOps e painel da plataforma em Python puro
- **Trivy e GitHub Actions** — scan de vulnerabilidades e workflows analisados pelos agentes
- **Docker** — imagem imutável do sistema de agentes
- **LocalStack + boto3** — AWS simulada dentro do cluster
- **Ollama** — LLM local servido dentro do cluster

## Conceitos de segurança abordados

- **Prompt injection** — vetores de ataque em sistemas com LLM, mitigações via structured output e separação de contextos (módulo 02)
- **Guardrails de ação** — human-in-the-loop, dry-run, menor privilégio por agente e o limite de travas por palavra-chave ou senha (módulo 06)
- **Supply chain** — triagem do backdoor do XZ Utils (CVE-2024-3094) e por que o dado do scanner também precisa ser conferido (módulo 06)

## Ferramentas auxiliares

### ntl (npm-task-list)

Utilitário de CLI que lê os scripts do `package.json` de cada projeto e exibe um menu interativo para rodá-los (setas + Enter), sem precisar digitar `npm run <nome>` de cor. Não é uma dependência dos projetos — é só uma conveniência de terminal.

Uso: entre na pasta do projeto desejado e rode:

```bash
ntl
```

Se o comando não for reconhecido, instale globalmente (necessário apenas uma vez por máquina):

```bash
npm install -g ntl
```
