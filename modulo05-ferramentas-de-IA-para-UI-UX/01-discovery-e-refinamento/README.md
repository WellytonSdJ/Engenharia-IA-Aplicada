# 01 — Discovery e refinamento com IA

Projeto **sem código de aplicação**: aqui o "código" são **prompts versionados**, dados de entrada e as saídas que o LLM gerou. O cenário é uma feature fictícia de banco digital, o **Pix Agendado**, e a IA entra antes de qualquer tela existir: para estressar o requisito, desenhar o fluxo, padronizar as mensagens e transformar feedback bruto de usuários em backlog.

> Os prompts foram pensados para o Google AI Studio (Gemini), mas funcionam em qualquer LLM: copie o conteúdo do prompt para o campo de *system instructions* e cole a entrada como mensagem.

## Estrutura

```text
01-discovery-e-refinamento/
├── docs/refinement/briefing-bruto.md     # o ticket "cru" do PO (entrada)
├── prompts/
│   ├── system-instructions-refinement.md # arquiteto que caça edge cases
│   ├── ux-writing-system.md              # UX writer: tom, voz e JSON de mensagens
│   ├── data-sanitizer.md                 # limpa PII e ruído dos feedbacks
│   ├── insights-distiller.md             # feedback limpo → backlog priorizado
│   └── readme-generator.md               # bônus: gerar README a partir do repo
├── report/
│   ├── refinamento-pix-aula-1.md         # saída: riscos, estados de UI, fluxo
│   ├── mermaid-detalhado-aula-2.md       # prompt + fluxograma Mermaid completo
│   ├── ux-writer-aula-3.md               # pedido de extração das mensagens
│   └── pt-BR.json                        # saída: dicionário de mensagens
└── data/
    ├── raw-feedbacks.json                # feedback bruto (com PII e lixo)
    ├── sanitized-feedbacks.json          # depois do sanitizer
    └── backlog.json                      # depois do distiller
```

## Pipeline

```text
briefing-bruto.md ──► [refinement] ──► riscos + estados de UI ──► [mermaid] ──► fluxograma
                                                   └──────────► [ux-writing] ──► pt-BR.json

raw-feedbacks.json ──► [sanitizer] ──► sanitized-feedbacks.json ──► [distiller] ──► backlog.json
```

Documentação de estudo em [`docs/`](./docs/README.md).
