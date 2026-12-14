import os
import sys
import subprocess

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header():
    print("""
========================================================================
   _  _______  ___   _ ___     ___  _  _    ___   _  ___   _ ___
  | |/ /  ___|/ _ \ | | \ \   / / || || |  / _ \ | |/ _ \ | | \ \ 
  | ' /| |__ | | | || | |\ \ / /| || || | | | | || | | | || | |\ \ 
  |  < |  __|| | | || | | \ V / |__   __| | | | || | | | || | | \ \ 
  | . \| |___| |_| || | |  | |     | |    | |_| || | |_| || | |  \ \ 
  |_|\_\____/ \___/ |_|_|  |_|     |_|     \___/ |_|\___/ |_|_|   \ \ 
========================================================================
           NEXUS PLATFORM COMMAND CENTER - AGENTIC OPERATIONS
========================================================================
    """)

LABS = {
    "1": ("Lab 1: Foundation (S3 Design & Compliance)", "labs/lab01_foundation.py"),
    "2": ("Lab 2: IaC Copilot (S3 Generation & Audit)", "labs/lab02_iac_copilot.py"),
    "3": ("Lab 3: K8s AI-Ops & GitOps Flow", "labs/lab03_k8s_ops.py"),
    "4": ("Lab 4: ReAct, Observabilidade & Self-Healing", "labs/lab04_troubleshooting.py"),
    "5": ("Lab 5: AIOps & Observabilidade Preditiva", "labs/lab05_aiops.py"),
    "6": ("Lab 6: ChatOps Slack Simulator (Streamlit App)", "streamlit run labs/lab06_chatops.py"),
    "7": ("Lab 7: Auditoria de Segurança AI (Trivy Real)", "labs/lab07_devsecops.py"),
    "8": ("Lab 8: Otimização de CI/CD (Pipeline Cache)", "labs/lab08_cicd.py"),
    "9": ("Lab 9: Auditoria FinOps (Zombie resources)", "labs/lab09_finops.py"),
    "10": ("Lab 10: RAG & Auto-Remediação (Runbooks)", "labs/lab10_remediation.py"),
    "11": ("Lab 11: Guardrails & Human-in-the-Loop", "labs/lab11_guardrails.py"),
    "12": ("Lab 12: Projeto Final (Orquestração Hierárquica)", "labs/lab12_projeto_final.py")
}

def main():
    while True:
        clear_screen()
        print_header()
        
        print("Selecione um laboratório para executar:")
        for key, (name, _) in sorted(LABS.items(), key=lambda x: int(x[0])):
            print(f"  [{key}] {name}")
            
        print("\nOutras Opções:")
        print("  [D] Iniciar Dashboard Streamlit Principal (ui/app.py)")
        print("  [Q] Sair")
        print("========================================================================")
        
        choice = input("Opção > ").strip().upper()
        
        if choice == 'Q':
            print("\nAté logo! Fechando central de controle Nexus.\n")
            break
        elif choice == 'D':
            print("\n🚀 Iniciando Streamlit Dashboard em ui/app.py...\n")
            try:
                subprocess.run(["streamlit", "run", "ui/app.py"])
            except KeyboardInterrupt:
                pass
        elif choice in LABS:
            name, cmd = LABS[choice]
            print(f"\n🚀 Executando {name}...\n")
            try:
                if cmd.startswith("streamlit run"):
                    subprocess.run(cmd.split())
                else:
                    # Run standard python script
                    subprocess.run([sys.executable, cmd])
            except KeyboardInterrupt:
                print("\n⚠️ Processo interrompido pelo usuário.")
            except Exception as e:
                print(f"\n❌ Erro ao executar módulo: {str(e)}")
            input("\nPressione Enter para continuar...")
        else:
            input("\n❌ Opção inválida! Pressione Enter para tentar novamente...")

if __name__ == "__main__":
    main()
