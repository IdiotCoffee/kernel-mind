
from dotenv import load_dotenv

from kernel_mind.generation.providers.factory import ProviderFactory
from kernel_mind.routing.classifier import QueryClassifier
from kernel_mind.routing.executor import QueryExecutor

load_dotenv()


def start_chat_session(runtime):

    print(f"\nConnected to: {runtime.repo_id}\nType 'exit' to quit.\n")

    # =====================================================
    # Provider (using factory)
    # =====================================================

    provider = ProviderFactory.create_from_env()

    # =====================================================
    # Router
    # =====================================================

    classifier = QueryClassifier()

    # =====================================================
    # Executor
    # =====================================================

    executor = QueryExecutor(
        runtime=runtime,
        provider=provider,
    )

    # =====================================================
    # Chat Loop
    # =====================================================

    while True:
        query = input("\n> ").strip()

        # -------------------------------------------------
        # Exit
        # -------------------------------------------------

        if query.lower() in ["exit", "quit"]:
            print("\nbye bye!\n")

            break

        # -------------------------------------------------
        # Empty Query
        # -------------------------------------------------

        if not query:
            continue

        # -------------------------------------------------
        # Query Classification
        # -------------------------------------------------

        mode = classifier.classify(query)

        print(f"\n[ROUTER] mode = {mode.value}\n")

        # -------------------------------------------------
        # Execute
        # -------------------------------------------------

        executor.execute(
            query=query,
            mode=mode,
        )
