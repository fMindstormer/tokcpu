// swift-transformers for `python -m tokcpu check` / `compat`, as one long-lived process. It answers the
// requests fuzz/compat.mjs answers, one JSON request per stdin line, one JSON answer per stdout line:
//   {"op": "load", "dir": ...}              load the folder's tokenizer.json, tokenizer_config.json (and
//                                             config.json); answers {runtimes: [name], errors: {name: message}}
//   {"op": "encode", "texts": [...]}        ids of each text, special tokens added (the default)
//   {"op": "decode", "ids": [[...], ...]}   text of each id list, special tokens skipped, no clean-up
//   {"op": "versions"}                      {runtimes: [name], os: ...}: Foundation, whose regexes and
//                                             Unicode tables swift-transformers uses, comes with the OS
// The first argument names the runtime: tokcpu/compat.py passes swift-transformers@<the version in
// Package.resolved>. A folder is loaded as AutoTokenizer.from(modelFolder:) loads it, the call MLX Swift makes,
// except that clean_up_tokenization_spaces is turned off, as on the Python side, where decode is given
// clean_up_tokenization_spaces=False (swift-transformers takes it only from the config). With --pretrained it
// is loaded as AutoTokenizer.from(pretrained:) loads a Hub repo once downloaded, which also picks a
// tokenizer class by name (LlamaTokenizer's legacy handling).
//
// swift-transformers does not throw from encode or decode: where they fail, they trap (a force-unwrapped id for
// a token the vocabulary lacks, say), and this process dies. compat.py then starts it again and retries the
// request one item at a time, recording the item that kills it.
import Foundation
import Hub
import Tokenizers

/// A request. Read with JSONDecoder: JSONSerialization drops a U+FEFF that starts a string.
struct Request: Decodable {
    let op: String
    let dir: String?
    let texts: [String]?
    let ids: [[Int]]?
}

@main
struct Bridge {
    static func main() async {
        let args = CommandLine.arguments.dropFirst()
        let name = args.first { !$0.hasPrefix("--") } ?? "swift-transformers"
        let pretrained = args.contains("--pretrained")
        // Answers go to the real stdout; whatever the library prints goes to stderr instead.
        let answers = FileHandle(fileDescriptor: dup(1), closeOnDealloc: true)
        dup2(2, 1)
        var tokenizer: Tokenizer?
        while let line = readLine() {
            var answer: [String: Any]
            if let req = try? JSONDecoder().decode(Request.self, from: Data(line.utf8)) {
                switch req.op {
                case "load":
                    tokenizer = nil
                    do {
                        tokenizer = try await load(req.dir ?? "", pretrained: pretrained)
                        answer = ["runtimes": [name], "errors": [String: String]()]
                    } catch {
                        answer = ["runtimes": [name], "errors": [name: message(error)]]
                    }
                case "encode":
                    answer = [:]
                    if let tokenizer {
                        answer[name] = (req.texts ?? []).map { tokenizer.encode(text: $0) }
                    }
                case "decode":
                    answer = [:]
                    if let tokenizer {
                        answer[name] = (req.ids ?? []).map { tokenizer.decode(tokens: $0, skipSpecialTokens: true) }
                    }
                case "versions":
                    answer = ["runtimes": [name], "os": ProcessInfo.processInfo.operatingSystemVersionString]
                default:
                    answer = ["error": "unknown op: \(req.op)"]
                }
            } else {
                answer = ["error": "not a JSON request"]
            }
            var data = (try? JSONSerialization.data(withJSONObject: answer)) ?? Data(#"{"error": "the answer is not JSON"}"#.utf8)
            data.append(0x0A)
            answers.write(data)
        }
    }

    static func load(_ dir: String, pretrained: Bool) async throws -> Tokenizer {
        let config = LanguageModelConfigurationFromHub(modelFolder: URL(fileURLWithPath: dir))
        guard let tokenizerConfig = try await config.tokenizerConfig else { throw TokenizerError.missingConfig }
        var settings = tokenizerConfig.dictionary(or: [:])
        settings["clean_up_tokenization_spaces"] = false
        let tokenizerData = try await config.tokenizerData
        if pretrained {
            return try AutoTokenizer.from(tokenizerConfig: Config(settings), tokenizerData: tokenizerData)
        }
        return try PreTrainedTokenizer(tokenizerConfig: Config(settings), tokenizerData: tokenizerData)
    }

    static func message(_ error: Error) -> String {
        String(((error as? LocalizedError)?.errorDescription ?? String(describing: error)).prefix(300))
    }
}
