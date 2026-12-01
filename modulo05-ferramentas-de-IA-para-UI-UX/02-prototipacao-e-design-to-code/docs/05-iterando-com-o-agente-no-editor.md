# Iterando com o agente no editor — pedidos pequenos, contexto explícito

> Este doc cobre como as peças dos docs anteriores foram **costuradas**: rotas, menu, fluxo transferência → comprovante e ajustes de responsividade, tudo por pedidos curtos ao agente do editor. Arquivos: os `.txt`/`.md` de pedido em [`prompts/`](../prompts/), [`.vscode/mcp.json`](../.vscode/mcp.json) e [`src/app/pix-transfer/`](../src/app/pix-transfer/pix-transfer.ts).
>
> **Em 30 segundos**
>
> - Dois tipos de prompt na unidade: **prompt de sistema** (`.md`, reutilizável, define regras) e **pedido** (`.txt`, uma tarefa só).
> - Pedidos bons são **pequenos** e dizem **quais arquivos** tocar, com `@arquivo`.
> - "Siga a documentação oficial do Angular 21" + o **Angular CLI MCP** reduzem código desatualizado.
> - Confira o diff: um pedido pode ser cumprido só pela metade (o menu hambúrguer ficou de fora).

---

## O que é

**Analogia: dar tarefa para um colega novo.** "Arruma o app" não funciona. "No `pix-transfer.ts`, quando o valor for ≤ 5000, esconde o form e mostra o comprovante passando nome e valor" funciona. O agente do editor é esse colega: rápido, mas só sabe o que você aponta.

| Prompt de sistema (`.md`) | Pedido (`.txt`) |
| --- | --- |
| `figma-to-angular.md`, `stitch-code-refactor.md`, `a11y-component-generator.md` | `componente-figma.txt`, `adicionar-fluxo-comprovante.txt`, `criacao-menu-extrato.txt` |
| Papel + regras + formato | Uma tarefa concreta |
| Reutilizado em vários pedidos | Usado uma vez |
| "Você está PROIBIDO de usar hex" | "Integre X em Y" |

> ✅ **Checkpoint**: o sistema diz **como** trabalhar; o pedido diz **o que** fazer agora.

---

## Como está no projeto: os pedidos

### 1. Integrar o comprovante na tela de transferência

```text
// prompts/adicionar-fluxo-comprovante.txt
integre o @pix-receipt.component.ts na nossa tela principal @pix-transfer.component.ts. Siga rigorosamente a documentação oficial do Angular (versão 21) para aplicar as melhores práticas. Atualize a regra no botão de confirmar: se o valor for válido e menor ou igual a 5000, o formulário de transferência deve sumir e o PixReceiptComponent deve ser renderizado, recebendo os dados via @Input. Use a sintaxe moderna de control flow (@if / @else) documentada pelo Angular no template para alternar entre as telas.
```

O resultado:

```typescript
// src/app/pix-transfer/pix-transfer.ts
  showErrorModal = signal(false);
  transferReceiptData = signal<{ nome: string, valor: number } | null>(null);

  onSubmit() {
    const amount = this.transferAmount() || 0;

    if (amount > 5000) {
      this.showErrorModal.set(true);
      return;
    }

    this.transferReceiptData.set({
      nome: this.pixKey(),
      valor: amount
    });
  }
```

```html
<!-- src/app/pix-transfer/pix-transfer.html -->
@if (transferReceiptData(); as receipt) {
<app-pix-receipt [nome]="receipt.nome" [valor]="receipt.valor"></app-pix-receipt>
} @else {
<section>
    <h2>Transferência Pix</h2>
```

O estado "qual tela mostrar" é um signal: `null` = formulário; com dados = comprovante. Sem rota nova, sem serviço.

### 2. Rota e menu

```text
// prompts/criacao-menu-extrato.txt
Agora, configure a rota '/extrato' no arquivo @app.routes.ts apontando para o recém-criado PixHistoryComponent. Depois, atualize a nossa barra de navegação lateral no @app.component.html adicionando um novo link para 'Extrato' logo abaixo do link do 'Pix', usando a diretiva routerLink oficial do Angular e mantendo as classes de estilo do nosso menu.
```

```typescript
// src/app/app.routes.ts
export const routes: Routes = [
    { path: '', redirectTo: '/pix', pathMatch: 'full' },
    { path: 'pix', loadComponent: () => import('./pix-transfer/pix-transfer').then(m => m.PixTransfer) },
    { path: 'extrato', loadComponent: () => import('./pix-history/pix-history.component').then(m => m.PixHistoryComponent) }
];
```

`loadComponent` com `import()` = **lazy loading**: o código do extrato só é baixado quando alguém entra em `/extrato`.

### Anatomia de um bom pedido

| Elemento | Exemplo |
| --- | --- |
| Arquivos com `@` | `@app.routes.ts`, `@app.component.html` |
| Uma mudança por frase | "configure a rota... Depois, atualize a navegação..." |
| Restrição de estilo | "mantendo as classes de estilo do nosso menu" |
| Fonte de verdade | "usando a diretiva routerLink oficial", "documentação oficial do Angular 21" |

---

## O Angular CLI MCP

```jsonc
// .vscode/mcp.json
{
  // For more information, visit: https://angular.dev/ai/mcp
  "servers": {
    "angular-cli": {
      "command": "npx",
      "args": ["-y", "@angular/cli", "mcp"]
    }
  }
}
```

É um **servidor MCP** (o protocolo visto no [módulo 03](../../../modulo03-mcp-na-pratica/05-mcps-do-zero/docs/01-construindo-mcp-server-do-zero.md)) que o próprio Angular CLI expõe. O agente do VS Code passa a ter tools para consultar a documentação e as boas práticas **da versão instalada** e informações do workspace.

Por que isso importa: o modelo foi treinado com muito Angular antigo. Escrever "siga a documentação oficial" no prompt ajuda; dar ao agente uma **tool** que busca a documentação de verdade ajuda mais.

```text
pedido "use @if/@else" ─► agente ─► (tool MCP) consulta doc/boas práticas do Angular ─► código atual
```

> ✅ **Checkpoint**: pedido pequeno + arquivos com `@` + fonte de verdade (doc ou MCP) = menos retrabalho.

---

## ⚠️ Pegadinhas

- **Nome de arquivo que não existe.** Os pedidos citam `@pix-receipt.component.ts`, `@pix-transfer.component.ts` e `@app.component.html`. Os arquivos reais são `pix-receipt.ts`, `pix-transfer.ts` e `app.html` (o Angular 21 mudou a convenção de nomes). O agente achou pelo contexto, mas com outro agente ou outro repositório isso falha. Use os nomes reais.
- **`nome` recebe a chave Pix.** O comprovante mostra "Destinatário: fulano@email.com", porque `nome: this.pixKey()`. O pedido não disse de onde viria o nome, e o modelo pegou o que tinha.
- **Pedido cumprido pela metade.** O `correcao_css.md` pede duas coisas: coluna no extrato (feito) e menu hambúrguer (não feito). Sempre confira **cada item** do pedido no diff.
- **Data de agendamento ignorada.** O formulário tem `schedulingDate`, mas ninguém usa. A regra "não pode agendar para hoje", que o [projeto 01](../../01-discovery-e-refinamento/docs/01-refinamento-de-requisitos-com-ia.md) refinou com tanto cuidado, não chegou ao código.

---

## 🧪 Exercício

O pedido de responsividade em [`correcao_css.md`](../prompts/correcao_css.md) tem uma segunda parte que **não foi implementada**:

> "Transforme-o em um menu colapsável. Crie um Signal 'isMenuOpen' no TypeScript. No mobile, esconda o menu lateral e exiba um botão de 'menu hambúrguer' do @material-symbols-outlined no topo para abrir/fechar a navegação."

Como seria:

```typescript
// src/app/app.ts (desenho do exercício)
protected readonly isMenuOpen = signal(false);
toggleMenu() { this.isMenuOpen.update(open => !open); }
```

```html
<!-- src/app/app.html (desenho do exercício) -->
<button class="menu-toggle" (click)="toggleMenu()" [attr.aria-expanded]="isMenuOpen()" aria-controls="main-nav" aria-label="Abrir menu">
  <span class="material-symbols-outlined" aria-hidden="true">menu</span>
</button>
<aside id="main-nav" [class.open]="isMenuOpen()"> ... </aside>
```

Faça com um pedido ao agente e confira: o `aria-expanded` veio? O botão só aparece abaixo de 600px? O menu fecha ao clicar num link?

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Pedido de integração | [`prompts/adicionar-fluxo-comprovante.txt`](../prompts/adicionar-fluxo-comprovante.txt) | `@arquivo`, doc oficial, `@if/@else` |
| Estado da tela em signal | [`pix-transfer.ts`](../src/app/pix-transfer/pix-transfer.ts) | `transferReceiptData`, regra de 5000 |
| Template alternando telas | [`pix-transfer.html`](../src/app/pix-transfer/pix-transfer.html) | `@if (...; as receipt)` |
| Pedido de rota/menu | [`prompts/criacao-menu-extrato.txt`](../prompts/criacao-menu-extrato.txt) | Duas mudanças, uma por frase |
| Rotas lazy | [`app.routes.ts`](../src/app/app.routes.ts) | `loadComponent` |
| Pedido de responsividade | [`prompts/correcao_css.md`](../prompts/correcao_css.md) | O que foi e o que não foi feito |
| Angular CLI MCP | [`.vscode/mcp.json`](../.vscode/mcp.json) | `npx @angular/cli mcp` |

---

⬅️ Anterior: [04 · Componentes acessíveis com IA](./04-componentes-acessiveis-com-ia.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [06 · Glossário](./06-glossario.md)**
