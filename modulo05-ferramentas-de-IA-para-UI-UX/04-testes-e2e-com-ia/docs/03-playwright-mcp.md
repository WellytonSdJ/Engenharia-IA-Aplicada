# Playwright MCP — o agente com olhos no navegador

> Este doc cobre o terceiro degrau: o agente de código **operando o navegador** pelo Playwright MCP. MCP já foi explicado no [módulo 03](../../../modulo03-mcp-na-pratica/05-mcps-do-zero/docs/01-construindo-mcp-server-do-zero.md), e o pipeline de agentes de teste Playwright, no [módulo 03, projeto 03](../../../modulo03-mcp-na-pratica/03-dev-instructions-agents/docs/02-pipeline-playwright-agents.md). Arquivos: [`.playwright-mcp/`](../.playwright-mcp/page-2026-04-05T23-23-05-990Z.yml).
>
> **Em 30 segundos**
>
> - O **Playwright MCP** é um servidor MCP que dá ao agente tools de navegador: abrir URL, clicar, digitar, tirar snapshot.
> - O agente não "vê" pixels: ele recebe a **árvore de acessibilidade** da página em YAML, com uma referência (`ref=e28`) por elemento.
> - Ele age **pela ref** ("digite em e28"), então não precisa inventar seletor.
> - Serve para explorar a tela, reproduzir bug, validar a feature que acabou de implementar e **depois** escrever o teste.
> - Bônus: se a árvore está ruim para o agente, está ruim para o leitor de tela.

---

## O que é

Nos degraus 1 e 2, a IA escrevia ou interpretava **um teste**. Aqui ela usa o navegador como você usaria: abre, olha, clica, confere.

**Analogia: o colega no compartilhamento de tela.** Você pede: "abre o cadastro de evento, preenche e me diz o que aparece". Ele não precisa saber o nome das classes CSS: ele lê o que está na tela ("o campo *Nome do Local*") e age. O Playwright MCP é o compartilhamento de tela do agente, só que em texto.

```text
agente ──(tool: navigate /event/new)──► Playwright MCP ──► navegador real
   ▲                                                         │
   └──────── snapshot YAML (árvore de acessibilidade) ◄──────┘
agente ──(tool: type ref=e28 "DevConf")──► ... ──(tool: click ref=e39)──► novo snapshot
```

> ✅ **Checkpoint**: o agente enxerga a página como **árvore de acessibilidade com refs**, e age pelas refs.

---

## Como está no projeto: os snapshots

A pasta `.playwright-mcp/` guarda o que o agente "viu" numa sessão. O snapshot do cadastro de evento:

```yaml
# .playwright-mcp/page-2026-04-05T23-23-05-990Z.yml (trecho)
- navigation [ref=e3]:
    - list [ref=e4]:
      - listitem [ref=e5]:
        - link "Cadastro de Evento" [active] [ref=e6] [cursor=pointer]:
          - /url: /event/new
...
    - heading "Cadastro de Local do Evento" [level=1] [ref=e23]
    - form "Cadastro de Local do Evento" [ref=e25]:
      - generic [ref=e26]:
        - generic [ref=e27]: Nome do Local
        - textbox "Nome do Local" [ref=e28]:
          - /placeholder: "Ex: Centro de Convenções"
...
        - spinbutton "Capacidade" [ref=e34]: "0"
...
        - button "Cadastrar Evento" [ref=e39]
```

| No YAML | De onde vem no HTML | Por que importa |
| --- | --- | --- |
| `textbox "Nome do Local"` | `<input id="nome">` + `<label for="nome">Nome do Local</label>` | O **nome acessível** vem do `<label>` |
| `spinbutton "Capacidade": "0"` | `<input type="number">` com valor 0 | Papel (`role`) inferido do tipo |
| `form "Cadastro de Local do Evento"` | `aria-labelledby="event-title"` | O form tem nome por causa do ARIA |
| `[active]` no link | `routerLinkActive="active"` | O agente sabe em que página está |
| `[ref=e28]` | (gerado pelo MCP) | O "endereço" que o agente usa para agir |

E o primeiro snapshot ([`...22-58-510Z.yml`](../.playwright-mcp/page-2026-04-05T23-22-58-510Z.yml)) mostra o dashboard vazio: "No submissions found. Be the first to submit a talk!" O agente consegue verificar o **empty state** sem você escrever uma linha de teste.

### O elo com acessibilidade

Os labels e o `aria-labelledby` que o [projeto 03](../../03-agentes-de-codigo-com-openspec/docs/03-feature-fullstack-guiada-por-spec.md) colocou "por acessibilidade" são exatamente o que torna a árvore legível para o agente. Um `<input>` sem label apareceria como `textbox [ref=e28]`, sem nome, e o agente teria de adivinhar.

> ✅ **Checkpoint**: página acessível = página que agentes conseguem operar. Mesma árvore, dois públicos.

---

## Os três degraus lado a lado

| | 1 · Cypress tradicional | 2 · `cy.prompt` | 3 · Playwright MCP |
| --- | --- | --- | --- |
| Quem age no navegador | O runner, seguindo código | O runner, seguindo código gerado | O agente, tool a tool |
| Onde fica o "teste" | Spec versionado | Frases versionadas + cache | Na conversa (snapshots como rastro) |
| Repetível no CI | Sim | Sim (com Cloud) | Não diretamente |
| Melhor uso | Regressão | Regressão com tela instável | Explorar, depurar, validar feature nova, **gerar** o teste do degrau 1 |

O fluxo mais produtivo junta os três: o agente **explora** com o MCP, **escreve** um spec tradicional com os nomes que viu na árvore, e o spec roda no CI.

---

## ⚠️ Pegadinhas

- **Snapshot não é teste.** Os `.yml` são o rastro de uma sessão, não uma asserção. Se ninguém transformar a exploração em spec, nada impede a regressão amanhã.
- **Refs não são estáveis.** `e28` vale para aquele snapshot. Na próxima carga da página, pode ser outro número. Nunca copie uma ref para um teste.
- **Snapshots commitados por acidente.** A pasta `.playwright-mcp/` é gerada a cada sessão e cresce rápido. Normalmente vai para o `.gitignore`; aqui ela foi mantida de propósito, como material de estudo.
- **O agente acredita na árvore.** Uma mensagem de erro sem `role="alert"` pode passar despercebida para ele, como passaria para um leitor de tela.

---

## 🧪 Exercício

1. Configure o Playwright MCP no seu agente de código (o servidor é o pacote `@playwright/mcp`, executado com `npx`) e peça: "abra `http://localhost:4200/talks/new`, envie uma proposta válida e me diga o que aparece no dashboard".
2. Peça ao agente, com base nos snapshots, um spec Cypress para o **dashboard** com os três estados (vazio, com dados, erro de API usando `cy.intercept`).
3. Remova o `<label for="nome">` do formulário de evento, tire um novo snapshot e compare a linha do campo.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Dashboard vazio | [`page-...22-58-510Z.yml`](../.playwright-mcp/page-2026-04-05T23-22-58-510Z.yml) | Empty state visto pelo agente |
| Formulário de evento | [`page-...23-05-990Z.yml`](../.playwright-mcp/page-2026-04-05T23-23-05-990Z.yml) | `textbox`, `spinbutton`, `button`, refs |
| Mesmo form, segundos depois | [`page-...23-17-624Z.yml`](../.playwright-mcp/page-2026-04-05T23-23-17-624Z.yml) | Compare com o anterior: o agente tira um snapshot novo a cada ação |
| Labels e ARIA que geram a árvore | [`event-registration.component.html`](../frontend/src/app/event-registration/event-registration.component.html) | `<label for>`, `aria-labelledby` |
| Menu com estado ativo | [`app.html`](../frontend/src/app/app.html) | `routerLinkActive` |

---

⬅️ Anterior: [02 · cy.prompt](./02-cy-prompt.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Glossário](./04-glossario.md)**
