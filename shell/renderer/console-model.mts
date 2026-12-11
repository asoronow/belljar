import type { ReferenceCommand } from "../shared/cli-reference.mjs";

/** The hash of the Console view. */
export const CONSOLE_HASH = "#console";

/** Commands of `belljar` the Console offers to paste, each one the reference lists. */
export const EXAMPLES = ["belljar --help", "belljar run --help", "belljar models status", "belljar atlas status"] as const;

/**
 * The commands of the reference a search finds. Every word of the search has
 * to be found, whatever its case: a command whose name and summary hold them
 * all is given whole, and any other with only the options that hold the
 * words its name does not. An empty search finds every command.
 */
export function searchReference(commands: readonly ReferenceCommand[], query: string): readonly ReferenceCommand[] {
  const words = query
    .toLowerCase()
    .split(/\s+/)
    .filter((word) => word !== "");
  if (words.length === 0) {
    return commands;
  }
  return commands.flatMap((command) => {
    const own = `${command.name} ${command.summary}`.toLowerCase();
    if (words.every((word) => own.includes(word))) {
      return [command];
    }
    const options = command.options.filter((option) => {
      const text = [...option.flags, option.value, ...option.choices, option.help].join(" ").toLowerCase();
      return words.every((word) => text.includes(word) || own.includes(word));
    });
    return options.length === 0 ? [] : [{ ...command, options }];
  });
}

/** What is told of the value of an option beside its name: its kind or choices, and whether it is required or what it defaults to. */
export function optionFacts(option: ReferenceCommand["options"][number]): string {
  const value = option.value === "flag" || option.choices.length === 0 ? option.value : option.choices.join(" | ");
  if (option.required) {
    return `${value} · required`;
  }
  return option.default === null ? value : `${value} · default ${option.default}`;
}
