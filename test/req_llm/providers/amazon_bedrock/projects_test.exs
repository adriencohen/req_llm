defmodule ReqLLM.Providers.AmazonBedrock.ProjectsTest do
  use ExUnit.Case, async: true

  alias ReqLLM.{Context, Providers.AmazonBedrock}

  @project "proj_abcdefghijklmnopqrst"

  setup do
    opts = [
      access_key_id: "AKIATEST",
      secret_access_key: "secretTEST",
      region: "us-east-1",
      provider_options: [project: @project]
    ]

    {:ok, context: Context.new([Context.user("Hello")]), opts: opts}
  end

  test "InvokeModel sends the project header", %{context: context, opts: opts} do
    {:ok, model} = ReqLLM.model("amazon-bedrock:anthropic.claude-3-haiku-20240307-v1:0")

    {:ok, request} = AmazonBedrock.prepare_request(:chat, model, context, opts)
    assert Req.Request.get_header(request, "x-amzn-bedrock-projectidentifier") == [@project]

    {:ok, stream} = AmazonBedrock.attach_stream(model, context, opts, ReqLLM.Finch)
    assert Map.new(stream.headers)["x-amzn-bedrock-projectidentifier"] == @project
  end

  test "Converse sends the project in the body", %{context: context, opts: opts} do
    {:ok, model} = ReqLLM.model("amazon-bedrock:anthropic.claude-3-haiku-20240307-v1:0")
    opts = Keyword.update!(opts, :provider_options, &Keyword.put(&1, :use_converse, true))

    {:ok, request} = AmazonBedrock.prepare_request(:chat, model, context, opts)
    {:ok, stream} = AmazonBedrock.attach_stream(model, context, opts, ReqLLM.Finch)

    for body <- [request.body, stream.body] do
      assert Jason.decode!(body)["projectIdentifier"] == @project
    end
  end

  test "embeddings send the project header", %{opts: opts} do
    {:ok, model} = ReqLLM.model("amazon-bedrock:cohere.embed-english-v3")

    {:ok, request} = AmazonBedrock.prepare_request(:embedding, model, "Hello", opts)
    assert Req.Request.get_header(request, "x-amzn-bedrock-projectidentifier") == [@project]
  end
end
