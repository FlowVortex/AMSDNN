import argparse
from datetime import datetime, timedelta
from pathlib import Path

from colorama import Fore, Back, Style, just_fix_windows_console

import matplotlib

matplotlib.use("Agg")

from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import InitProcessGroupKwargs, broadcast_object_list

from amsdnn.configuration import AMSDNNConfig, AMSDNNPreTrainingConfig
from amsdnn.trainer import AMSDNNPreTrainer

just_fix_windows_console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pretrain the AMSDNN mode-label model."
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Generation output directory. Required unless --online is set.",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Generate each batch during training instead of reading parquet.",
    )
    parser.add_argument("--online-num-workers", type=int, default=1)
    parser.add_argument("--online-records-per-length", type=int, default=2000)
    parser.add_argument("--preset", default="amsdnn-small")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--test-batch-size", type=int, default=512)
    parser.add_argument("--num-training-steps", type=int, default=100000)
    parser.add_argument("--num-evaluation-steps", type=int, default=2000)
    parser.add_argument("--num-test-steps", type=int, default=32)
    parser.add_argument("--num-warmup-steps", type=int, default=1024)
    parser.add_argument("--time-loss-weight", type=float, default=1.0)
    parser.add_argument("--mask-loss-weight", type=float, default=0.1)
    parser.add_argument("--order-loss-weight", type=float, default=0.001)
    parser.add_argument("--psd-loss-weight", type=float, default=0.05)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help=(
            "Load only the model weights from --resume. The step counter, "
            "optimizer, and learning-rate schedule start from this run."
        ),
    )
    parser.add_argument(
        "--data-type",
        default="equal_length",
        choices=("equal_length", "variable_length"),
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--project-name", default="amsdnn")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--logging", default="swanlab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--longest-lengths",
        type=int,
        default=0,
        help="Load only this many longest lengths. Zero uses every length.",
    )
    return parser.parse_args()


def _run_name(args: argparse.Namespace, accelerator: Accelerator) -> str:
    """
    Choose one checkpoint directory name and give it to every process.

    The shell passes the same ``--run-name`` to all processes. Without that
    argument, only the main process reads the clock or the resume path, then
    shares the result. Separate clocks can fall on different seconds and make
    each process write a different directory.
    """
    if args.run_name:
        return args.run_name
    name = None
    if accelerator.is_main_process:
        if args.resume and not args.weights_only:
            resume = Path(args.resume)
            name = (
                resume.parent.name if resume.name.startswith("step-") else resume.name
            )
        else:
            name = "amsdnn_" + datetime.now().strftime("%Y%m%d%H%M%S")
    names = [name]
    if accelerator.num_processes > 1:
        broadcast_object_list(names, from_process=0)
    return names[0]


def main() -> None:
    args = parse_args()
    if not args.online and not args.dataset:
        raise SystemExit("--dataset is required unless --online is set")
    # Drawing the test PDFs happens on the main process. The other ranks wait
    # at a barrier, and the default 10-minute NCCL timeout fires before a
    # length of 64 figures is finished.
    accelerator = Accelerator(
        dataloader_config=DataLoaderConfiguration(
            split_batches=False,
            dispatch_batches=False,
        ),
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=2))],
    )

    accelerator.print(
        Fore.RED
        + Style.BRIGHT
        + "Starting AMSDNN Pre-Training: "
        + Style.RESET_ALL
        + args.preset
    )
    accelerator.print(
        Fore.RED
        + Style.BRIGHT
        + "Learning Rate: "
        + Style.RESET_ALL
        + str(args.learning_rate)
    )
    accelerator.print(
        Fore.RED
        + Style.BRIGHT
        + "Train Batch Size: "
        + Style.RESET_ALL
        + str(args.train_batch_size)
    )
    accelerator.print(
        Fore.RED
        + Style.BRIGHT
        + "Test Batch Size: "
        + Style.RESET_ALL
        + str(args.test_batch_size)
    )
    accelerator.print(
        Fore.RED
        + Style.BRIGHT
        + "Num Training Steps: "
        + Style.RESET_ALL
        + str(args.num_training_steps)
    )

    accelerator.print("Creating the AMSDNN Model Configuration", end=" -> ")
    model_config = AMSDNNConfig.from_preset(args.preset)
    accelerator.print(Fore.GREEN + "Done" + Style.RESET_ALL)

    accelerator.print("Creating the AMSDNN Training Configuration", end=" -> ")
    training_config = AMSDNNPreTrainingConfig(
        learning_rate=args.learning_rate,
        train_batch_size=args.train_batch_size,
        test_batch_size=args.test_batch_size,
        num_training_steps=args.num_training_steps,
        num_evaluation_steps=args.num_evaluation_steps,
        num_warmup_steps=args.num_warmup_steps,
        time_loss_weight=args.time_loss_weight,
        mask_loss_weight=args.mask_loss_weight,
        order_loss_weight=args.order_loss_weight,
        psd_loss_weight=args.psd_loss_weight,
        random_seed=args.seed,
        project_name=args.project_name,
        run_name=_run_name(args, accelerator),
        logging=args.logging,
    )
    accelerator.print(Fore.GREEN + "Done" + Style.RESET_ALL)

    accelerator.print("Creating the AMSDNN Trainer", end=" -> ")
    trainer = AMSDNNPreTrainer(
        model_config=model_config,
        training_config=training_config,
        accelerator=accelerator,
        dataset_dir=args.dataset or "",
        resume_from_checkpoint=args.resume,
        load_weights_only=args.weights_only,
        output_dir=args.output_dir,
        data_type=args.data_type,
        num_workers=args.num_workers,
        num_test_steps=args.num_test_steps,
        longest_lengths=args.longest_lengths,
        online=args.online,
        online_num_workers=args.online_num_workers,
        online_records_per_length=args.online_records_per_length,
    )
    accelerator.print(Fore.GREEN + "Done" + Style.RESET_ALL)

    accelerator.print(
        Fore.BLUE + Style.BRIGHT + "Running the AMSDNN Pre-Training" + Style.RESET_ALL
    )
    trainer.run()
    accelerator.print(
        Fore.BLUE + Style.BRIGHT + "Finished AMSDNN Pre-Training" + Style.RESET_ALL
    )


if __name__ == "__main__":
    main()
