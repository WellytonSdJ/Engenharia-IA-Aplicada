# Glossário — 04-devsecops-cicd-e-finops

Termos já cobertos nos glossários dos projetos [01](../../01-fundamentos-e-iac-copilot/docs/05-glossario.md) (CrewAI, compliance as code, Checkov), [02](../../02-kubernetes-gitops-e-troubleshooting/docs/05-glossario.md) (rollback, canary) e [03](../../03-aiops-preditivo-e-chatops/docs/05-glossario.md) (PromQL `rate()`) não são repetidos aqui.

---

## DevSecOps

| Termo | Definição |
| --- | --- |
| **DevSecOps** | Segurança integrada ao ciclo de desenvolvimento e operação, não no fim. |
| **CVE** | Identificador público de uma vulnerabilidade (ex.: CVE-2024-3094). |
| **Severidade / CVSS** | Gravidade da vulnerabilidade (LOW a CRITICAL), geralmente pelo score CVSS. |
| **Trivy** | Scanner open source de vulnerabilidades em imagens, sistemas de arquivos e IaC. |
| **Snyk** | Plataforma comercial de análise de vulnerabilidades em dependências. |
| **Fadiga de alertas** | Quando o excesso de alertas faz o time ignorar até os importantes. |
| **Falso positivo** | Alerta de risco que não se aplica ao seu uso real. |
| **Exploit** | Código ou técnica que aproveita uma vulnerabilidade. |
| **Triagem** | Classificar achados por urgência real antes de agir. |
| **Backdoor** | Acesso escondido inserido de propósito num software. |
| **XZ Utils / `liblzma`** | Biblioteca de compressão do Linux; alvo do backdoor CVE-2024-3094. |
| **Supply chain attack** | Ataque que compromete uma dependência para atingir quem a usa. |
| **`FixedVersion`** | Campo do Trivy com a versão que corrige a vulnerabilidade. |
| **SOC 2 / ISO 27001** | Padrões de auditoria de segurança e gestão da informação. |
| **Pré-auditor** | Agente que organiza evidências e aponta lacunas antes da auditoria humana. |

---

## CI/CD

| Termo | Definição |
| --- | --- |
| **CI/CD** | Integração e entrega contínuas: build, testes e deploy automáticos. |
| **GitHub Actions** | Plataforma de CI/CD do GitHub; workflows em YAML. |
| **Workflow / job / step** | O pipeline / um bloco que roda num runner / cada comando de um job. |
| **Runner** | Máquina que executa os jobs; tempo de runner custa dinheiro. |
| **`actions/cache`** | Action que salva e restaura diretórios entre execuções. |
| **Chave de cache** | Identificador do cache; com `hashFiles('package-lock.json')`, muda quando o lock muda. |
| **`restore-keys`** | Prefixos de fallback quando não há cache com a chave exata. |
| **`npm ci`** | Instalação limpa e exata a partir do lockfile, indicada para CI. |
| **CI adaptativo** | Rodar só os jobs afetados pelos arquivos alterados. |
| **Gate de qualidade** | Etapa que bloqueia a promoção se um critério falhar. |
| **Auto-rollback** | Reversão automática quando as métricas pós-deploy pioram. |

---

## FinOps

| Termo | Definição |
| --- | --- |
| **FinOps** | Prática de gestão financeira da nuvem compartilhada entre engenharia e finanças. |
| **Recurso zumbi** | Recurso pago e sem uso (disco solto, IP não associado, snapshot antigo). |
| **EBS** | Elastic Block Store: disco da AWS; `available` = não está ligado a nenhuma instância. |
| **Elastic IP** | IP público fixo da AWS; cobrado quando não está associado. |
| **EC2** | Máquinas virtuais da AWS (`m5.4xlarge`, `t3.medium`, ...). |
| **Rightsizing** | Ajustar o tamanho do recurso ao uso real. |
| **Instância spot** | Capacidade ociosa com grande desconto, que pode ser interrompida. |
| **Infracost** | Ferramenta que estima o custo de mudanças de Terraform, inclusive no PR. |
| **Snapshot** | Cópia de um volume num ponto no tempo; barata e permite restaurar. |

---

⬅️ Anterior: [03 · FinOps com IA](./03-finops-com-ia.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 05, [Runbooks, guardrails e orquestração](../../05-runbooks-guardrails-e-orquestracao/docs/00-START-HERE.md)**
