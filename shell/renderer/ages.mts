/** The age ranges the server has an atlas for, the adult one first and the young ones by age. */
export const AGE_RANGES = ["adult", "p4_6", "p7_10", "p11_17", "p18_27", "p28_55"] as const;
export type AgeRange = (typeof AGE_RANGES)[number];

export function isAgeRange(value: unknown): value is AgeRange {
  return AGE_RANGES.some((range) => range === value);
}
