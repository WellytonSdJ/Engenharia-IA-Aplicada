# Refinamento de requisitos com IA — o rubber duck que responde de volta

> Este doc cobre o tema da unidade: usar o LLM para **estressar um requisito** antes de escrever código. Os arquivos são [`system-instructions-refinement.md`](../prompts/system-instructions-refinement.md), o [briefing](./refinement/briefing-bruto.md) e a saída [`refinamento-pix-aula-1.md`](../report/refinamento-pix-aula-1.md).
>
> **Em 30 segundos**
>
> - Um ticket "pronto" quase sempre só descreve o **caminho feliz**. Os bugs moram no resto.
> - Damos ao LLM um **papel** (arquiteto + UX), uma **tarefa** e um **formato de saída**: ele devolve riscos, estados de UI e regras conflitantes.
> - O valor não é o texto bonito. É a **lista de perguntas** que você leva para o PO antes da sprint.
> - O prompt é um **artefato do repositório**: versionado, revisável e reutilizável como qualquer código.

---

## O que é

**Rubber ducking** é explicar seu problema para um patinho de borracha: no meio da explicação, você acha o furo sozinho. O patinho não fala nada.

O **rubber ducking estruturado** troca o patinho por um LLM com instruções claras. Ele **responde**, e responde num formato fixo: "isso aqui você esqueceu, isso aqui conflita, essa tela vai precisar de um estado de loading".

**Analogia: o revisor chato da gráfica.** Antes de imprimir 10 mil folhetos, alguém lê procurando erro. Não é quem escreveu (essa pessoa já não vê mais o texto). O LLM faz o papel de revisor chato do requisito, e é barato rodar de novo a cada versão do ticket.

```text
briefing cru (6 linhas)
      │
      ▼
┌──────────────────────────────┐
│ system instructions          │   papel: Arquiteto + UX
│  • caminhos infelizes        │   tarefa: achar o que falta
│  • estados de UI             │   formato: 4 seções fixas
│  • segurança / conflitos     │
└──────────────────────────────┘
      │
      ▼
riscos + estados + cenários ocultos + regras conflitantes
      │
      ▼
perguntas para o PO  →  ticket refinado
```

> ✅ **Checkpoint**: o LLM aqui não escreve código. Ele escreve **perguntas** que evitam código errado.

---

## A entrada: um ticket que parece pronto

```markdown
<!-- docs/refinement/briefing-bruto.md -->
**Regras:**
- O limite diário é R$ 5.000,00.
- Não pode agendar para o mesmo dia (se for hoje, é Pix normal).
- Tem que ter um botão para cancelar o agendamento depois.
```

Três regras, todas no caminho feliz. Nenhuma palavra sobre: senha, o que acontece se a chave Pix mudar até a data, até quando dá para cancelar, o que mostrar se a lista de agendamentos estiver vazia.

---

## Como está no projeto: as system instructions

```yaml
# prompts/system-instructions-refinement.md
  papel: Arquiteto de Software Sênior e Especialista em UX
  tarefa: Analisar requisitos de negócio brutos e extrair todos os cenários ocultos, edge cases e estados de UI necessários para o desenvolvimento Front-End.
  regras:
    Identifique 'Caminhos Infelizes' (Unhappy Paths) que o PO esqueceu de mapear.
    Liste os estados de carregamento (Loading), vazio (Empty States) e de erro (Error States) necessários para a interface.
    Aponte falhas de segurança ou regras de negócio conflitantes no texto original.
    Forneça a saída em Markdown estruturado, focando em ser acionável para um desenvolvedor."

  formato_saida:
    analise_de_risco: Pontos cegos do requisito
    mapeamento_de_estados: Lista de estados de UI que o Dev precisará criar,
    cenarios_ocultos: Cenários de uso que o PO não mencionou,
    regras_de_negocio_conflitantes: Regras de negócio que estão em conflito ou são inseguras
```

As quatro peças de um bom system prompt, que vão se repetir em **todos** os prompts do módulo:

| Peça | Neste prompt | Por que importa |
| --- | --- | --- |
| **Papel** | Arquiteto sênior + UX | Puxa o vocabulário e o nível de exigência certos |
| **Tarefa** | Extrair cenários ocultos e estados de UI | Diz o que é "sucesso" |
| **Regras** | Unhappy paths, loading/empty/error, segurança | Lista de checagem que o modelo percorre |
| **Formato de saída** | 4 seções com nome fixo | Saída comparável entre rodadas e entre tickets |

**System instructions** (ou *system prompt*) são a parte que vale para a conversa inteira; a mensagem do usuário muda a cada turno. No AI Studio é um campo separado; nas APIs é a mensagem com papel `system`.

> ✅ **Checkpoint**: papel + tarefa + regras + formato. Faltou um, a saída fica genérica.

---

## O que a IA devolveu

Trechos de [`refinamento-pix-aula-1.md`](../report/refinamento-pix-aula-1.md):

| Seção | Achado | Por que é ouro |
| --- | --- | --- |
| Risco | **Limite noturno**: o limite cai à noite; o agendamento precisa respeitar o horário em que será **executado** | Regra regulatória que ninguém escreveu no ticket |
| Risco | **Janela de cancelamento**: até quando dá para cancelar? | Sem isso, o botão "cancelar" vira bug em produção |
| Risco | **MFA**: agendamento é promessa de transferência, deve pedir senha/biometria | Furo de segurança |
| Risco | **Saldo futuro**: 5 agendamentos de R$ 1.000 com R$ 1.000 na conta | Concorrência que o back-end precisa decidir |
| Estado de UI | Date picker com hoje e passado desabilitados | Previne o erro em vez de mostrá-lo |
| Estado de UI | Loading **por item** ao cancelar | Evita clique duplo |
| Dica de dev | `x-idempotency-key` no header | Rede 3G oscilando não duplica o Pix |

Repare no tipo de achado: quase nada é "código". É **decisão de produto** que o dev teria de inventar sozinho no meio da sprint.

### Os 3 estados que toda tela tem (e todo ticket esquece)

```text
        ┌─────────┐
        │ Loading │ ──► dados chegaram? ──┬─► sim, com itens ──► Conteúdo
        └─────────┘                      ├─► sim, lista vazia ─► Empty state
                                         └─► falhou ──────────► Error state
```

O prompt pede esses três explicitamente. É o checklist mais barato de UX que existe, e você vai vê-lo de novo nos dashboards dos projetos [03](../../03-agentes-de-codigo-com-openspec/docs/00-START-HERE.md) e [05](../../05-ia-integrada-ao-app/docs/00-START-HERE.md).

> ✅ **Checkpoint**: todo componente que busca dados tem pelo menos loading, vazio e erro.

---

## Prompts como artefatos versionados

Os prompts moram em `prompts/`, em Markdown, no git. Isso não é detalhe:

| Prompt solto no chat | Prompt versionado no repo |
| --- | --- |
| Some quando a aba fecha | Tem histórico (`git log`) |
| Cada dev escreve o seu | O time reutiliza o mesmo |
| Ninguém revisa | Entra em PR como código |
| Não dá para ligar à saída | Briefing → prompt → saída ficam lado a lado (**rastreabilidade**) |

A regra prática: se o prompt gerou algo que entrou no produto (um fluxo, um JSON de mensagens, um backlog), ele vai para o repositório junto com a saída.

---

## ⚠️ Pegadinhas

- **Aceitar a análise como verdade.** O "limite noturno de R$ 1.000" é plausível, mas é o LLM falando. Toda regra regulatória sugerida vira **pergunta** para o PO/compliance, não requisito direto.
- **Pedir "analise esse requisito" sem formato.** Você recebe uma redação escolar. O formato fixo é o que torna a saída acionável e comparável.
- **Refinar sem contexto do produto.** O modelo não sabe que seu app já tem MFA, nem qual é o limite real. Inclua o que já existe, senão ele "descobre" coisas que você já resolveu.
- **Prompt com sintaxe meio quebrada funciona... até não funcionar.** O nosso mistura um YAML informal com uma aspa sobrando (`desenvolvedor."`). O LLM tolera, mas um parser não. Se o prompt um dia for lido por código, padronize.

---

## 🧪 Exercício

1. **Seu ticket.** Pegue um ticket real do seu trabalho, rode com o mesmo system prompt e conte quantos itens você **não** tinha pensado.
2. **README gerado.** O [`readme-generator.md`](../prompts/readme-generator.md) pede ao modelo que leia a árvore do repositório e escreva o README (arquitetura do pipeline, como usar, stack). Troque o placeholder de URL pelo seu repositório e compare com o [`README.md`](../README.md) deste projeto. O que o modelo **inferiu errado** só pelos nomes dos arquivos?

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Entrada crua | [`docs/refinement/briefing-bruto.md`](./refinement/briefing-bruto.md) | Só caminho feliz |
| System instructions | [`prompts/system-instructions-refinement.md`](../prompts/system-instructions-refinement.md) | Papel, tarefa, regras, formato |
| Saída da análise | [`report/refinamento-pix-aula-1.md`](../report/refinamento-pix-aula-1.md) | Riscos, estados de UI, dicas de idempotência e acessibilidade |
| Prompt bônus | [`prompts/readme-generator.md`](../prompts/readme-generator.md) | Mesmo padrão de 4 peças aplicado a documentação |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · Fluxos com Mermaid](./02-fluxos-com-mermaid.md)**
