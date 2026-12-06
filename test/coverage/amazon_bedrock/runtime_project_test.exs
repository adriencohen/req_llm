defmodule ReqLLM.Coverage.AmazonBedrock.RuntimeProjectTest do
  @moduledoc """
  Record with REQ_LLM_FIXTURES_MODE=record.
  """
  use ExUnit.Case, async: false

  import ReqLLM.Test.Helpers

  @moduletag :coverage
  @moduletag provider: "amazon_bedrock"
  @moduletag timeout: 180_000

  test "runs Converse in a project on bedrock-runtime" do
    opts =
      fixture_opts("converse_project",
        max_tokens: 64,
        provider_options: [region: "eu-west-1", use_converse: true, project: "default"]
      )

    {:ok, response} =
      ReqLLM.generate_text(
        "amazon_bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0",
        "Say hi in two words.",
        opts
      )

    assert ReqLLM.Response.text(response) =~ ~r/\S/
  end
end
