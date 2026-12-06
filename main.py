from src.llm import generate_response

def main():
    prompt = input("Enter your prompt: ")

    response = generate_response(prompt)

    print("\nGemini Response:")
    print(response)


if __name__ == "__main__":
    main()
