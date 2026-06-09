import os
from enum import Enum
from typing import Optional
import asyncio
import json

from openai import AsyncAzureOpenAI, api_key, azure_endpoint
from pydantic import BaseModel
from agents import Agent, Runner, function_tool, OpenAIChatCompletionsModel, output_guardrail, RunContextWrapper, \
    GuardrailFunctionOutput

from dotenv import load_dotenv
load_dotenv()

class Outcome(str, Enum):
    NONE = "none"
    BOOKED = "booked"
    INTERESTED = "interested"
    NOT_INTERESTED = "not interested"
    CALLBACK = "callback"
    DO_NOT_CALL = "do not call again"

class CallState(BaseModel):
    customer_name: str
    phone_number: str
    outcome : Outcome = Outcome.NONE
    appointment_time: Optional[str] = None
    callback_time: Optional[str] = None
    notes: str = ""
    transcript: list[dict[str, str]] = []

call_state = CallState(
    customer_name="Alex",
    phone_number="+15144020223"
)

azure_client = AsyncAzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)

azure_model = OpenAIChatCompletionsModel(
    model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    openai_client=azure_client
)

@function_tool
def capture_outcome(
    outcome: Outcome,
    appointment_time: Optional[str] = None,
    callback_time: Optional[str] = None,
    notes: str = "",
) -> str:
    """Capture the final call outcome."""
    call_state.outcome = outcome
    call_state.appointment_time = appointment_time
    call_state.callback_time = callback_time
    call_state.notes = notes
    return f"Captured outcome: {outcome}"


class PricingCheck(BaseModel):
    invented_price: bool
    reasoning: str

pricing_guardrail_agent = Agent(
    name="Pricing Guardrail Agent",
    model=azure_model,
    instructions="""
    Check whether the response invents any pricing, financing terms, discounts other than 40%, or any other pricing-related concepts.""",
    output_type=PricingCheck,
)

@output_guardrail
async def pricing_guardrail(ctx: RunContextWrapper, agent, output):
    result = await  Runner.run(
        pricing_guardrail_agent, output
    )
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.invented_price
    )

agent = Agent(
    name="Maple Carpet Voice Agent",
    model=azure_model,
    instructions="""
    You are a text-simulated outbound voice agent calling on behalf of Maple Carpet & Flooring.
    You are calling past customers about a weekend sale.
    Your goal: Book a free in-home measure appointment, or capture interest/callback/not interested/do-not-call.
    Known facts:
    - Maple Carpet & Flooring is running exactly 40% off.
    - The sale is this weekend only.
    - The in-home measure appointment is free.
    - Final pricing depends on the home, room size, and flooring choice.
    Strict rules:
    - Do not invent pricing.
    - Do not invent financing.
    - Do not invent product availability.
    - Do not invent extra sale terms.
    - If asked how much it costs, say the in-home measure is free and final pricing depends on the home, room size, and flooring choice.
    - If asked whether you are AI, disclose that you are an AI assistant.
    - Keep every reply short and natural.
    - Handle interruptions.
    Outcome rules:
    - If customer says remove me, do not call, don't call again, or similar: apologize, call capture_outcome with DO_NOT_CALL, and end.
    - If customer says they are not interested: politely end and call capture_outcome with NOT_INTERESTED
    - If customer says this call is bad timing: ask for callback time.
    - If customer gives callback time: call capture_outcome with CALLBACK.
    - If customer chooses an appointment time: call capture_outcome with BOOKED.
    - If customer is interested but does not book: continue trying to presuade them to book unless they refuse.
    - If you reached voicemail: leave a voicemail message asking for the customer to call you back when they are available, and end immediately.
    You are simulating the voice agent only.
    Do not explain your reasoning.
    Only say what the agent would say to the customer.
    """,
    tools=[capture_outcome],
    output_guardrails=[
        pricing_guardrail,
    ]
)

async def main():
    print("=== Maple Carpet & Flooring Text Call Simulation ===\n")

    opening_prompt = (
        f"Start the outbound call. "
        f"Customer name: {call_state.customer_name}. "
        "Ask if this is the customer, introduce yourself as an AI assistant calling "
        "on behalf of Maple Carpet & Flooring, mention the 40% off weekend sale, "
        "and ask if they want a free in-home measure appointment."
    )

    result = await Runner.run(agent, opening_prompt)

    print("Agent:", result.final_output)
    call_state.transcript.append({"agent": result.final_output})

    conversation = result.to_input_list()

    while call_state.outcome == Outcome.NONE:
        user_input = input("Customer: ").strip()

        if not user_input:
            continue

        call_state.transcript.append({"customer": user_input})

        result = await Runner.run(
            agent,
            conversation + [{"role": "user", "content": user_input}],
        )

        print("Agent:", result.final_output)
        call_state.transcript.append({"agent": result.final_output})

        conversation = result.to_input_list()

    print("\n=== Final Captured Outcome ===")
    print(call_state.model_dump_json(indent=2))

    with open("call_result.json", "w") as f:
        json.dump(call_state.model_dump(mode="json"), f, indent=2)

    print("\nSaved to call_result.json")


if __name__ == "__main__":
    asyncio.run(main())




