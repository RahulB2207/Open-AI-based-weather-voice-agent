from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel,Field
from typing import Optional
import requests
import json
import speech_recognition as sr
from openai import AsyncOpenAI
import asyncio
from openai.helpers import LocalAudioPlayer

load_dotenv()
async_openai = AsyncOpenAI()


client = OpenAI()
r = sr.Recognizer()

async def speech_to_text(speech : str):
    async with async_openai.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice="cedar",
        instructions="speak in positive and polite tone like a news anchor",
        response_format="pcm",
        input=speech

    ) as response:
        await LocalAudioPlayer().play(response)
        

class Validate_input(BaseModel):
    step: str = Field(..., description="The ID of the step it may be PLAN, OUTPUT, TOOL, OBSERVE, START")
    content: Optional[str] = Field(None,description="The optional string content for conversation")
    tool: Optional[str] = Field(None,description="The id of tool to call")
    tool_input: Optional[str] = Field(None,description="input params for the tool")



def get_city_weather(city:str):
    url=f" https://wttr.in/{city.lower()}?format=%C+%t"
    response = requests.get(url)

    if response.status_code == 200:
        return f"The weather in {city} is {response.text}"
    return "Something went wrong"

available_tools = {
    "get_city_weather":get_city_weather,
}
SYSTEM_PROMPT = """
You're an expert AI assistant in resolving user queries using chain of thought prompting, 
you work on START, PLAN, TOOL and OUTPUT steps
you need to first PLAN what needs to be done. The plan can be multiple steps
once you think enough plan has been done, finally you can give an ouput
you are also executing an TOOL if it is available or if it is required to call it 
for every tool call wait for the observe step which is the output from called tool

AVAILABLE TOOLS:
get_city_weather(city:str)  = this tool takes city as an input
run_command = this tool takes an input from the user and using cli commands it create some files and make chnages in that file accordingly


Rules:
-strictly follow the JSON output format
-only run one setp at a time
-the Sequence of step is START (where user give an input), PLAN (that can be multiple times) and finally OUTPUT (which is going to the displayed to the user)

Output JSON Format:
{"step":"START" | "PLAN" | "OUTPUT" | "TOOL" , "content":"string", "tool":"string","tool_input":"string"}

Example:
START: Hey, what is the current weathe in goa
PLAN:{"step":"PLAN", "content":"Seems like user is interested finding the weather in goa"}
PLAN:{"step":"PLAN", "content":"by looking at the problem we should execute an available tool"}
PLAN:{"step":"PLAN", "content":"from the available tool i think get_city_weather(city) will give us an desired output"}
TOOL:{"step":"TOOL", "tool":"get_city_weather","input":"goa"}
OBSERVE:{"step":"OBSERVE", "tool":"get_city_weather", "input":"goa", "output":"we get an output as goa has current weather as 22%C with clouds"}
PLAN:{"step":"PLAN", "content":"i guess i got an weather of an goa"}
OUTPUT:{"step":"OUTPUT", "content":"cloudy with 22%C"
"""
message_history = [
        {"role":"system", "content":SYSTEM_PROMPT},
        ]
def main():
    while True:
        with sr.Microphone() as source: # accessing device microphone
            r.adjust_for_ambient_noise(source) #removing background noise from the audio
            r.pause_threshold = 2 # we start voice recoginization after 2s and also stops listening after detetting 2s of slience

            print("speak something....")
            audio = r.listen(source=source) # we are listening the user's audio

            print("processing Audio.... (STT)")
            text_formate = r.recognize_google(audio) # converting audio to text using Google's free Speech-to-Text API.

            print("User input > ", text_formate )

        message_history.append({"role":"user","content":text_formate})

        while True:
            response = client.chat.completions.parse(
                model="gpt-4o",
                response_format=Validate_input,
                messages= message_history
            )
            raw_result = response.choices[0].message.content
            message_history.append({"role":"assistant","content":raw_result})
            parsed_result = response.choices[0].message.parsed
           

            if parsed_result.step == "START":
                print(f"💡 {parsed_result.content}")
                continue
            
            if parsed_result.step == "PLAN":
                print(f"🧠 {parsed_result.content}")
                continue

            if parsed_result.step == "TOOL":
                tool_to_call = parsed_result.tool
                input_city = parsed_result.tool_input
                tool_response = available_tools[tool_to_call](input_city)
                message_history.append({"role":"developer","content":json.dumps({
                    "step":"OBSERVE", "tool":tool_to_call, "tool_input":input_city, "output":tool_response
                })})
                continue


            if parsed_result.step == "OUTPUT":
                print(f"🤖 {parsed_result.content}")
                asyncio.run(speech_to_text(parsed_result.content))
                break

main()


